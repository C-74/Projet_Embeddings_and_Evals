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

using TracerProvider tracerProvider = Sdk.CreateTracerProviderBuilder()
    .AddSource(ServiceSourceName)
    .SetResourceBuilder(ResourceBuilder.CreateDefault()
        .AddService("novapay-rag-csharp")
        .AddAttributes([new KeyValuePair<string, object>("openinference.project.name", "tp-evals-novapay")]))
    .AddOtlpExporter(opt =>
    {
        opt.Endpoint = new Uri("http://localhost:6006/v1/traces");
        opt.Protocol = OtlpExportProtocol.HttpProtobuf;
    })
    .Build();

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

// Exécution des 2 Experiments dans Phoenix : V1 (naïf) puis V2 (optimisé)
await RunPhoenixExperimentAsync("rag-system-v1-naif", isV2: false);
await RunPhoenixExperimentAsync("rag-system-v2-optimise", isV2: true);

// Force l'envoi de tous les spans en attente vers http://localhost:6006 avant de quitter
tracerProvider.ForceFlush();

Console.WriteLine("\n======================================================================");
Console.WriteLine("  TERMINÉ ! Ouvre http://localhost:6006 dans ton navigateur :");
Console.WriteLine("   1. Onglet Projects -> 'tp-evals-novapay' : traces, spans & chunks ChromaDB (Palier 1)");
Console.WriteLine("   2. Onglet Datasets -> '" + datasetName + "' -> Experiments : comparaison V1 vs V2 (Palier 2)");
Console.WriteLine($"   Appels API Gemini réels : {gemini.LiveApiCalls} | Lectures cache : {gemini.CacheHits}");
Console.WriteLine("======================================================================");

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
    }

    Console.WriteLine($"  -> {golden.Count} traces + évaluations envoyées pour {experimentName}.");
}
