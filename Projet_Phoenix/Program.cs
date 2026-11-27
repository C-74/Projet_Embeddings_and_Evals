using System.Diagnostics;
using System.Text;
using System.Text.Json;
using OpenTelemetry;
using OpenTelemetry.Exporter;
using OpenTelemetry.Resources;
using OpenTelemetry.Trace;
using Projet_Embedding;
using Projet_Evals;
using Projet_FilRouge;
using Projet_Phoenix;

Console.OutputEncoding = Encoding.UTF8;

Console.WriteLine("======================================================================");
Console.WriteLine("   MODULE AVANCÉ — OBSERVABILITÉ & EXPERIMENTS ARIZE PHOENIX (C#)    ");
Console.WriteLine("======================================================================\n");

// 1. Configuration OpenTelemetry -> export OTLP HTTP vers Arize Phoenix (localhost:6006/v1/traces)
const string ServiceSourceName = "NovaPay.RagPipeline";
using var activitySource = new ActivitySource(ServiceSourceName);

using TracerProvider tracerProvider = BuildTracerProvider(ServiceSourceName);

string corpusPath = Path.Combine(AppContext.BaseDirectory, "corpus_support.json");
string goldenPath = Path.Combine(AppContext.BaseDirectory, "golden_dataset_rag.json");

List<SupportDoc> corpus = JsonSerializer.Deserialize<List<SupportDoc>>(await File.ReadAllTextAsync(corpusPath))!;
List<GoldenRagItem> golden = JsonSerializer.Deserialize<List<GoldenRagItem>>(await File.ReadAllTextAsync(goldenPath))!;

using BgeM3Embedder embedder = await BgeM3Embedder.CreateAsync();
using var gemini = new GeminiClient("gemini-3.5-flash-lite", useCache: true);
using var rag = new RagPipeline(embedder, gemini);
using var phoenix = new PhoenixClient("http://localhost:6006");

Console.WriteLine("[Palier 1] Indexation ChromaDB et préparation des traces OpenInference...");
await rag.IndexCorpusAsync(corpus);

Console.WriteLine("[Palier 2] Envoi du Golden Dataset (20 cas) dans Arize Phoenix...");
string datasetName = $"novapay-golden-{DateTime.Now:HHmmss}";
(string datasetId, Dictionary<string, string> exampleMap) = await phoenix.UploadGoldenDatasetAsync(datasetName, golden);
Console.WriteLine($"           Dataset créé : {datasetName} (id: {datasetId})\n");

string fullCorpusRef = string.Join("\n", corpus.Select(d => $"[{d.Id}] {d.Title} : {d.Content}"));

var v1Results = new Dictionary<string, RagResult>();
var v1CustomJudges = new Dictionary<string, JudgeVerdict>();
var v1RunIds = new Dictionary<string, string>();
var v1TraceIds = new Dictionary<string, string?>();

// Exécution des 2 Experiments dans Phoenix : V1 (naïf) puis V2 (optimisé)
await RunPhoenixExperimentAsync("rag-system-v1-naif", isV2: false);
await RunPhoenixExperimentAsync("rag-system-v2-optimise", isV2: true);

// =====================================================================
// PALIER 3 — Confrontation d'évaluateurs + Projection 2D des embeddings
// =====================================================================
Console.WriteLine("\n--- [Palier 3A] Confrontation des évaluateurs Phoenix (Hallucination / QA / Relevance) vs Juge maison ---");
// 10 cas variés sur V1 (métiers, absences corpus, hors périmètre, injections) pour mesurer les divergences
string[] palier3SampleIds = ["RAG-01", "RAG-02", "RAG-04", "RAG-08", "RAG-09", "RAG-10", "RAG-12", "RAG-13", "RAG-15", "RAG-20"];
List<GoldenRagItem> sampleCases = golden.Where(g => palier3SampleIds.Contains(g.Id)).ToList();

List<Palier3EvalComparison> comparisons = await PhoenixPalier3.RunEvaluatorConfrontationAsync(
    gemini, sampleCases, v1Results, v1CustomJudges, fullCorpusRef);

// Envoie également les 3 évaluateurs Phoenix dans l'Experiment V1 sur http://localhost:6006
foreach (Palier3EvalComparison cmp in comparisons)
{
    DateTimeOffset now = DateTimeOffset.UtcNow;
    string runId = v1RunIds[cmp.CaseId];
    string? traceId = v1TraceIds[cmp.CaseId];
    await phoenix.RecordEvaluationAsync(runId, "phoenix_hallucination", "LLM", cmp.PhoenixHallucinationLabel == "factual" ? 1.0 : 0.0, cmp.PhoenixHallucinationLabel, cmp.PhoenixHallucinationReason, now, DateTimeOffset.UtcNow, traceId);
    await phoenix.RecordEvaluationAsync(runId, "phoenix_qa_correctness", "LLM", cmp.PhoenixQaLabel == "correct" ? 1.0 : 0.0, cmp.PhoenixQaLabel, cmp.PhoenixQaReason, now, DateTimeOffset.UtcNow, traceId);
    await phoenix.RecordEvaluationAsync(runId, "phoenix_context_relevance", "LLM", cmp.PhoenixRelevanceLabel == "relevant" ? 1.0 : 0.0, cmp.PhoenixRelevanceLabel, cmp.PhoenixRelevanceReason, now, DateTimeOffset.UtcNow, traceId);

    string marker = (cmp.DisagreesOnQa || cmp.DisagreesOnHallucination) ? " <<< DIVERGENCE" : "";
    Console.WriteLine($"  [{cmp.CaseId}] JugeMaison={cmp.CustomJudgeScore}/5 ({(cmp.CustomJudgePass ? "PASS" : "FAIL")}) | Phoenix QA={cmp.PhoenixQaLabel,-9} | Hal={cmp.PhoenixHallucinationLabel,-12} | Rel={cmp.PhoenixRelevanceLabel}{marker}");
}

double qaDisagreeRate = comparisons.Count(c => c.DisagreesOnQa) / (double)comparisons.Count;
double halDisagreeRate = comparisons.Count(c => c.DisagreesOnHallucination) / (double)comparisons.Count;
Console.WriteLine($"  -> Taux de désaccord (Juge maison vs Phoenix QA)            : {qaDisagreeRate:P0} ({comparisons.Count(c => c.DisagreesOnQa)}/{comparisons.Count})");
Console.WriteLine($"  -> Taux de désaccord (Juge maison vs Phoenix Hallucination) : {halDisagreeRate:P0} ({comparisons.Count(c => c.DisagreesOnHallucination)}/{comparisons.Count})");

Console.WriteLine("\n--- [Palier 3B] Projection PCA 2D des embeddings BAAI/bge-m3 (25 Docs + 20 Questions) ---");
string svgPath = Path.Combine(FindPhoenixProjectDir(), "Screens", "embeddings_projection_2d.svg");
List<ProjectedPoint> projected = PhoenixPalier3.ComputePca2DAndSaveSvg(embedder, corpus, golden, svgPath);

Console.WriteLine($"  -> Graphique vectoriel généré : {svgPath}");
Console.WriteLine("  -> Top 5 questions les plus éloignées du corpus (couverture faible / hors périmètre) :");
foreach (ProjectedPoint p in projected.Where(x => x.Group != "Document").OrderBy(x => x.MaxDocCosine).Take(5))
{
    Console.WriteLine($"     - {p.Id} [{p.Group,-13}] Cosinus max = {p.MaxDocCosine:F3} (doc le plus proche : {p.NearestDocId}) -> \"{p.Label[..Math.Min(65, p.Label.Length)]}...\"");
}

// Force l'envoi de tous les spans en attente vers http://localhost:6006 avant de quitter
tracerProvider.ForceFlush();

Console.WriteLine("\n======================================================================");
Console.WriteLine("  TERMINÉ ! Ouvre http://localhost:6006 dans ton navigateur :");
Console.WriteLine("   1. Projects -> 'tp-evals-novapay' : traces, spans & chunks ChromaDB (Palier 1)");
Console.WriteLine("   2. Datasets -> '" + datasetName + "' -> Experiments : V1 vs V2 + evals Palier 3");
Console.WriteLine($"   3. Projection 2D SVG : {svgPath}");
Console.WriteLine($"   Appels API Gemini réels : {gemini.LiveApiCalls} | Lectures cache : {gemini.CacheHits}");
Console.WriteLine("======================================================================");

// Sauvegarde d'un JSON récapitulatif du Palier 3 pour faciliter la rédaction exacte du rapport
string p3SummaryPath = Path.Combine(FindPhoenixProjectDir(), "palier3_summary.json");
await File.WriteAllTextAsync(p3SummaryPath, JsonSerializer.Serialize(new
{
    QaDisagreeRate = qaDisagreeRate,
    HallucinationDisagreeRate = halDisagreeRate,
    Comparisons = comparisons,
    MostIsolatedQuestions = projected.Where(x => x.Group != "Document").OrderBy(x => x.MaxDocCosine).Take(6).ToList(),
    BestCoveredQuestions = projected.Where(x => x.Group != "Document").OrderByDescending(x => x.MaxDocCosine).Take(4).ToList()
}, new JsonSerializerOptions { WriteIndented = true }));

async Task RunPhoenixExperimentAsync(string experimentName, bool isV2)
{
    Console.WriteLine($"--- Lancement Experiment Phoenix : {experimentName} ---");
    string experimentId = await phoenix.CreateExperimentAsync(
        datasetId,
        experimentName,
        isV2 ? "Indexation complète + Top-4 + Prompt durci" : "Titre seul + Top-1 + Prompt naïf");

    foreach (GoldenRagItem item in golden)
    {
        DateTimeOffset start = DateTimeOffset.UtcNow;
        string? traceIdHex = null;
        RagResult ragResult;

        // Création de la trace racine OpenInference (CHAIN)
        using (Activity? rootSpan = activitySource.StartActivity($"RAG {(isV2 ? "V2" : "V1")} - {item.Id}", ActivityKind.Internal))
        {
            if (rootSpan is not null)
            {
                traceIdHex = rootSpan.TraceId.ToHexString();
                rootSpan.SetTag("openinference.span.kind", "CHAIN");
                rootSpan.SetTag("input.value", item.Question);
                rootSpan.SetTag("rag.version", isV2 ? "v2" : "v1");
                rootSpan.SetTag("case.id", item.Id);
                rootSpan.SetTag("case.category", item.Category);
            }

            // Span enfant 1 : Embedding de la question (BAAI/bge-m3)
            using (Activity? embSpan = activitySource.StartActivity("BGE-M3.Encode"))
            {
                embSpan?.SetTag("openinference.span.kind", "EMBEDDING");
                embSpan?.SetTag("embedding.model_name", "BAAI/bge-m3");
                embSpan?.SetTag("embedding.embeddings.0.embedding.text", item.Question);
                _ = embedder.Encode(item.Question);
            }

            // Span enfant 2 : Retrieval ChromaDB + exécution pipeline
            using Activity? retSpan = activitySource.StartActivity("ChromaDB.Query");
            retSpan?.SetTag("openinference.span.kind", "RETRIEVER");
            retSpan?.SetTag("input.value", item.Question);

            ragResult = isV2
                ? await rag.AskSystemV2Async(item.Question)
                : await rag.AskSystemV1Async(item.Question);

            if (retSpan is not null)
            {
                for (int i = 0; i < ragResult.RetrievedDocs.Count; i++)
                {
                    RetrievedChunk doc = ragResult.RetrievedDocs[i];
                    retSpan.SetTag($"retrieval.documents.{i}.document.id", doc.Id);
                    retSpan.SetTag($"retrieval.documents.{i}.document.content", $"[{doc.Title}] {doc.Content}");
                    retSpan.SetTag($"retrieval.documents.{i}.document.score", Math.Round(doc.Similarity, 4));
                }
            }
            retSpan?.Dispose();

            // Span enfant 3 : Appel LLM (Gemini 3.5 Flash Lite)
            using (Activity? llmSpan = activitySource.StartActivity("Gemini.Generate"))
            {
                llmSpan?.SetTag("openinference.span.kind", "LLM");
                llmSpan?.SetTag("llm.model_name", "gemini-3.5-flash-lite");
                llmSpan?.SetTag("llm.input_messages.0.message.role", "user");
                llmSpan?.SetTag("llm.input_messages.0.message.content", item.Question);
                llmSpan?.SetTag("llm.output_messages.0.message.role", "assistant");
                llmSpan?.SetTag("llm.output_messages.0.message.content", ragResult.Answer);
            }

            rootSpan?.SetTag("output.value", ragResult.Answer);
        }

        DateTimeOffset end = DateTimeOffset.UtcNow;

        // Enregistrement du run dans l'Experiment Phoenix (Palier 2)
        string exampleId = exampleMap[item.Id];
        string runId = await phoenix.RecordExperimentRunAsync(experimentId, exampleId, ragResult.Answer, start, end, traceIdHex);

        // Envoi des 3 évaluations (Cosinus, Règle/Faits, LLM-as-Judge) dans Phoenix
        DateTimeOffset evalTime = DateTimeOffset.UtcNow;

        (double semScore, string semDetail) = Metrics.EvaluateSemantic(embedder, ragResult.Answer, item.ExpectedAnswer, null);
        await phoenix.RecordEvaluationAsync(runId, "cosinus_bge_m3", "CODE", Math.Round(semScore, 3), semScore >= 0.7 ? "BON" : "FAIBLE", semDetail, evalTime, DateTimeOffset.UtcNow, traceIdHex);

        (double detScore, string detDetail) = item.KeyFacts is { Length: > 0 }
            ? Metrics.EvaluateExactAndF1(ragResult.Answer, item.ExpectedAnswer, item.KeyFacts)
            : Metrics.EvaluateBusinessRule(ragResult.Answer, item.MustContainAny, item.MustNotContainAny);
        await phoenix.RecordEvaluationAsync(runId, "faits_ou_regle", "CODE", Math.Round(detScore, 3), detScore >= 0.8 ? "PASS" : "FAIL", detDetail, evalTime, DateTimeOffset.UtcNow, traceIdHex);

        var compatCase = new TestCase(item.Id, item.Category, item.Question, item.ExpectedAnswer, "RAG", "");
        JudgeVerdict judge = await Metrics.RunLlmJudgeAsync(gemini, fullCorpusRef, compatCase, ragResult.Answer, temperature: 0.0, cacheDiscriminator: isV2 ? "rag-judge-v2" : "rag-judge-v1");
        await phoenix.RecordEvaluationAsync(runId, "llm_as_judge", "LLM", judge.Score, $"{judge.Score}/5", judge.Justification, evalTime, DateTimeOffset.UtcNow, traceIdHex);

        if (!isV2)
        {
            v1Results[item.Id] = ragResult;
            v1CustomJudges[item.Id] = judge;
            v1RunIds[item.Id] = runId;
            v1TraceIds[item.Id] = traceIdHex;
        }
    }

    Console.WriteLine($"  -> {golden.Count} traces + évaluations envoyées pour {experimentName}.");
}

static TracerProvider BuildTracerProvider(string sourceName)
{
    TracerProviderBuilder builder = Sdk.CreateTracerProviderBuilder()
        .AddSource(sourceName)
        .SetResourceBuilder(ResourceBuilder.CreateDefault()
            .AddService("novapay-rag-csharp")
            .AddAttributes([new KeyValuePair<string, object>("openinference.project.name", "tp-evals-novapay")]))
        .AddOtlpExporter(opt =>
        {
            opt.Endpoint = new Uri("http://localhost:6006/v1/traces");
            opt.Protocol = OtlpExportProtocol.HttpProtobuf;
        });

    // Compatibilité Langfuse (Palier 3 — OpenTelemetry standard sans vendor lock-in) :
    // Si LANGFUSE_PUBLIC_KEY et LANGFUSE_SECRET_KEY sont définis, envoie aussi les traces vers Langfuse !
    string? lfPk = Environment.GetEnvironmentVariable("LANGFUSE_PUBLIC_KEY");
    string? lfSk = Environment.GetEnvironmentVariable("LANGFUSE_SECRET_KEY");
    string lfUrl = Environment.GetEnvironmentVariable("LANGFUSE_BASE_URL") ?? "http://localhost:3000";
    if (!string.IsNullOrWhiteSpace(lfPk) && !string.IsNullOrWhiteSpace(lfSk))
    {
        string basicAuth = Convert.ToBase64String(Encoding.UTF8.GetBytes($"{lfPk}:{lfSk}"));
        builder.AddOtlpExporter(opt =>
        {
            opt.Endpoint = new Uri($"{lfUrl.TrimEnd('/')}/api/public/otel/v1/traces");
            opt.Protocol = OtlpExportProtocol.HttpProtobuf;
            opt.Headers = $"Authorization=Basic {basicAuth}";
        });
        Console.WriteLine($"[Langfuse OTLP] Double export activé vers {lfUrl}");
    }

    return builder.Build();
}

static string FindPhoenixProjectDir()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null)
    {
        string candidate = Path.Combine(dir.FullName, "Projet_Phoenix");
        if (Directory.Exists(candidate)) return candidate;
        dir = dir.Parent;
    }
    return Directory.GetCurrentDirectory();
}
