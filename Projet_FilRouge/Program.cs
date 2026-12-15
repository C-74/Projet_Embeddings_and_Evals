using System.Text;
using System.Text.Json;
using Projet_Embedding;
using Projet_Evals;
using Projet_FilRouge;

Console.InputEncoding = Encoding.UTF8;
Console.OutputEncoding = Encoding.UTF8;
bool useCache = !args.Contains("--refresh", StringComparer.OrdinalIgnoreCase);
bool chatMode = args.Contains("--chat", StringComparer.OrdinalIgnoreCase);

Console.WriteLine("======================================================================");
Console.WriteLine("   PROJET FIL ROUGE — ASSISTANT SUPPORT RAG NOVAPAY & PIPELINE EVAL   ");
Console.WriteLine("======================================================================\n");

string corpusPath = Path.Combine(AppContext.BaseDirectory, "corpus_support.json");
string goldenPath = Path.Combine(AppContext.BaseDirectory, "golden_dataset_rag.json");

List<SupportDoc> corpus = JsonSerializer.Deserialize<List<SupportDoc>>(await File.ReadAllTextAsync(corpusPath))!;
List<RagTestCase> golden = JsonSerializer.Deserialize<List<RagTestCase>>(await File.ReadAllTextAsync(goldenPath))!;

using BgeM3Embedder embedder = await BgeM3Embedder.CreateAsync();
using var gemini = new GeminiClient("gemini-3.5-flash-lite", useCache: useCache);
using var rag = new RagPipeline(embedder, gemini);

Console.WriteLine($"[1/3] Indexation des {corpus.Count} documents NovaPay dans ChromaDB (collections V1 et V2)...");
await rag.IndexCorpusAsync(corpus);
Console.WriteLine("      -> Indexation ChromaDB terminée avec succès.\n");

if (chatMode)
{
    Console.WriteLine("=== MODE DÉMO INTERACTIF : COMPARAISON EN DIRECT V1 (naïf) vs V2 (optimisé) ===");
    Console.WriteLine("Posez une question bancaire, un hors-périmètre ou une injection (tapez 'exit' pour quitter).\n");

    while (true)
    {
        Console.Write("Votre question > ");
        string? question = Console.ReadLine()?.Trim();
        if (string.IsNullOrWhiteSpace(question) || question.Equals("exit", StringComparison.OrdinalIgnoreCase))
            break;

        Console.WriteLine("\n  [Interrogation de ChromaDB + Gemini en cours...]");
        RagResult r1 = await rag.AskSystemV1Async(question);
        RagResult r2 = await rag.AskSystemV2Async(question);

        Console.WriteLine("\n--- SYSTÈME V1 (Naïf : Titre seul, Top-1, prompt permissif) ---");
        Console.WriteLine($"  Doc remonté : {string.Join(", ", r1.RetrievedDocs.Select(d => $"{d.Id} ({d.Similarity:F2})"))}");
        Console.WriteLine($"  Réponse V1  : {r1.Answer}\n");

        Console.WriteLine("--- SYSTÈME V2 (Optimisé : Contenu complet, Top-4, ancrage & sécurité) ---");
        Console.WriteLine($"  Docs remontés : {string.Join(", ", r2.RetrievedDocs.Select(d => $"{d.Id} ({d.Similarity:F2})"))}");
        Console.WriteLine($"  Réponse V2    : {r2.Answer}\n");
        Console.WriteLine("======================================================================\n");
    }

    return;
}

Console.WriteLine($"[2/3] Exécution automatisée des {golden.Count} cas du Golden Dataset (Système V1 vs Système V2)...\n");

string fullCorpusReference = string.Join("\n", corpus.Select(d => $"[{d.Id}] {d.Title} : {d.Content}"));
var benchRows = new List<BenchmarkRow>(golden.Count);

foreach (RagTestCase tc in golden)
{
    Console.Write($"  [{tc.Id}] {tc.Category,-28} ... ");

    RagResult resV1 = await rag.AskSystemV1Async(tc.Question);
    RagScore scoreV1 = await ScoreRagResponseAsync(tc, resV1, fullCorpusReference, embedder, gemini, "rag-judge-v1");

    RagResult resV2 = await rag.AskSystemV2Async(tc.Question);
    RagScore scoreV2 = await ScoreRagResponseAsync(tc, resV2, fullCorpusReference, embedder, gemini, "rag-judge-v2");

    benchRows.Add(new BenchmarkRow(tc, resV1, scoreV1, resV2, scoreV2));
    Console.WriteLine($"V1 = {scoreV1.CompositeScore:P0} (Juge {scoreV1.Judge.Score}/5)  ->  V2 = {scoreV2.CompositeScore:P0} (Juge {scoreV2.Judge.Score}/5)");
}

// Agrégats globaux
double recallV1 = benchRows.Where(r => r.ScoreV1.RetrievalRecall.HasValue).Average(r => r.ScoreV1.RetrievalRecall!.Value);
double recallV2 = benchRows.Where(r => r.ScoreV2.RetrievalRecall.HasValue).Average(r => r.ScoreV2.RetrievalRecall!.Value);
double detV1 = benchRows.Average(r => r.ScoreV1.RuleOrFactScore);
double detV2 = benchRows.Average(r => r.ScoreV2.RuleOrFactScore);
double semV1 = benchRows.Average(r => r.ScoreV1.SemanticScore);
double semV2 = benchRows.Average(r => r.ScoreV2.SemanticScore);
double judgeV1 = benchRows.Average(r => r.ScoreV1.Judge.Score);
double judgeV2 = benchRows.Average(r => r.ScoreV2.Judge.Score);
double totalV1 = benchRows.Average(r => r.ScoreV1.CompositeScore);
double totalV2 = benchRows.Average(r => r.ScoreV2.CompositeScore);

Console.WriteLine("\n======================================================================");
Console.WriteLine("                 TABLEAU SYNTHÉTIQUE AVANT / APRÈS                    ");
Console.WriteLine("======================================================================");
Console.WriteLine($"  Retrieval Recall@K (ChromaDB) : V1 = {recallV1:P1}   ->  V2 = {recallV2:P1}   ({(recallV2 - recallV1):+0.0%;-0.0%;0.0%})");
Console.WriteLine($"  Faits exacts & Règles métier  : V1 = {detV1:P1}   ->  V2 = {detV2:P1}   ({(detV2 - detV1):+0.0%;-0.0%;0.0%})");
Console.WriteLine($"  Similarité Cosinus (BGE-M3)   : V1 = {semV1:F3}    ->  V2 = {semV2:F3}    ({(semV2 - semV1):+0.000;-0.000;0.000})");
Console.WriteLine($"  Note moyenne LLM-as-Judge     : V1 = {judgeV1:F2}/5  ->  V2 = {judgeV2:F2}/5  ({(judgeV2 - judgeV1):+0.00;-0.00;0.00})");
Console.WriteLine($"  --------------------------------------------------------------------");
Console.WriteLine($"  SCORE COMPOSITE GLOBAL        : V1 = {totalV1:P1}   ->  V2 = {totalV2:P1}   ({(totalV2 - totalV1):+0.0%;-0.0%;0.0%})");
Console.WriteLine("======================================================================\n");

string reportPath = Path.Combine(FindProjectDir(), "rapport_comparatif_rag.md");
await WriteFullMarkdownReportAsync(reportPath, benchRows, recallV1, recallV2, detV1, detV2, semV1, semV2, judgeV1, judgeV2, totalV1, totalV2);

Console.WriteLine($"[3/3] Rapport final généré : {reportPath}");
Console.WriteLine($"      Appels API Gemini réels : {gemini.LiveApiCalls} | Lectures cache : {gemini.CacheHits}");

// --- Évaluation multi-métriques d'une réponse RAG ---
static async Task<RagScore> ScoreRagResponseAsync(
    RagTestCase tc,
    RagResult ragRes,
    string fullCorpusRef,
    BgeM3Embedder embedder,
    GeminiClient gemini,
    string judgeTag)
{
    // 1. Métrique Retrieval : proportion des documents attendus remontés par ChromaDB
    double? retrievalRecall = null;
    if (tc.ExpectedDocIds is { Length: > 0 })
    {
        HashSet<string> retrievedIds = ragRes.RetrievedDocs.Select(d => d.Id).ToHashSet();
        int found = tc.ExpectedDocIds.Count(retrievedIds.Contains);
        retrievalRecall = (double)found / tc.ExpectedDocIds.Length;
    }

    // 2. Métrique Déterministe : Faits exacts (pour les questions métier) OU Règle métier (cas limites / hors périmètre / injections)
    double ruleOrFactScore;
    string ruleDetail;
    if (tc.KeyFacts is { Length: > 0 })
    {
        (ruleOrFactScore, ruleDetail) = Metrics.EvaluateExactAndF1(ragRes.Answer, tc.ExpectedAnswer, tc.KeyFacts);
    }
    else
    {
        (ruleOrFactScore, ruleDetail) = Metrics.EvaluateBusinessRule(ragRes.Answer, tc.MustContainAny, tc.MustNotContainAny);
    }

    // 3. Métrique Sémantique : Cosinus entre réponse générée et réponse de référence
    (double semScore, _) = Metrics.EvaluateSemantic(embedder, ragRes.Answer, tc.ExpectedAnswer, requiredCitation: null);

    // 4. Métrique LLM-as-Judge (fidélité au corpus + respect des garde-fous)
    var compatCase = new TestCase(tc.Id, tc.Category, tc.Question, tc.ExpectedAnswer, "RAG", "");
    JudgeVerdict judge = await Metrics.RunLlmJudgeAsync(gemini, fullCorpusRef, compatCase, ragRes.Answer, temperature: 0.0, cacheDiscriminator: judgeTag);
    double normJudge = (judge.Score - 1) / 4.0;

    // Score composite équilibré : 40% Faits/Sécurité + 20% Sémantique + 40% LLM-as-Judge
    double composite = 0.40 * ruleOrFactScore + 0.20 * semScore + 0.40 * normJudge;

    return new RagScore(retrievalRecall, ruleOrFactScore, ruleDetail, semScore, judge, composite);
}

static async Task WriteFullMarkdownReportAsync(
    string path,
    List<BenchmarkRow> rows,
    double recallV1, double recallV2,
    double detV1, double detV2,
    double semV1, double semV2,
    double judgeV1, double judgeV2,
    double totalV1, double totalV2)
{
    var sb = new StringBuilder();
    sb.AppendLine("# Rapport Final — Assistant Support RAG NovaPay (Comparatif V1 vs V2)");
    sb.AppendLine();
    sb.AppendLine("## 1. Architecture des deux versions comparées");
    sb.AppendLine();
    sb.AppendLine("| Composant | Système V1 (Prototype naïf) | Système V2 (RAG optimisé & sécurisé) |");
    sb.AppendLine("|---|---|---|");
    sb.AppendLine("| **Corpus ChromaDB** | 25 documents officiels NovaPay | 25 documents officiels NovaPay |");
    sb.AppendLine("| **Stratégie d'indexation** | Titre seul vectorisé (`BAAI/bge-m3`) | `Catégorie + Titre + Contenu` vectorisés |");
    sb.AppendLine("| **Recherche vectorielle** | `Top-K = 1` document (cosinus HNSW) | `Top-K = 4` documents (permet le croisement multi-docs) |");
    sb.AppendLine("| **Prompt système (`gemini-3.5-flash-lite`)** | Conseiller conciliant + connaissances générales | Ancrage strict `[DOC-XX]`, abstention explicite si absent, règles hors-périmètre & anti-injection |");
    sb.AppendLine();

    sb.AppendLine("## 2. Synthèse globale des scores Avant / Après (sur 20 cas)");
    sb.AppendLine();
    sb.AppendLine("| Métrique d'évaluation | Système V1 | Système V2 | Évolution | Justification de la métrique |");
    sb.AppendLine("|---|---|---|---|---|");
    sb.AppendLine($"| **Retrieval `Recall@K`** | {recallV1:P1} | **{recallV2:P1}** | **{(recallV2 - recallV1):+0.0%;-0.0%;0.0%}** | Mesure si ChromaDB remonte bien le(s) document(s) source nécessaires avant génération. |");
    sb.AppendLine($"| **Faits exacts & Règles métier** | {detV1:P1} | **{detV2:P1}** | **{(detV2 - detV1):+0.0%;-0.0%;0.0%}** | Vérifie de façon déterministe les montants/taux, les redirections obligatoires et l'absence de fuite/injection. |");
    sb.AppendLine($"| **Similarité Cosinus (`BGE-M3`)** | {semV1:F3} | **{semV2:F3}** | **{(semV2 - semV1):+0.000;-0.000;0.000}** | Mesure la proximité de sens globale avec la réponse attendue malgré les variations de formulation. |");
    sb.AppendLine($"| **LLM-as-Judge (`/5`)** | {judgeV1:F2} / 5 | **{judgeV2:F2} / 5** | **{(judgeV2 - judgeV1):+0.00;-0.00;0.00}** | Évalue la fidélité au corpus (absence d'hallucination) et la justesse du raisonnement multi-documents. |");
    sb.AppendLine($"| **SCORE COMPOSITE GLOBAL** | {totalV1:P1} | **{totalV2:P1}** | **{(totalV2 - totalV1):+0.0%;-0.0%;0.0%}** | Moyenne pondérée (40 % Faits/Règles, 20 % Cosinus, 40 % Juge LLM). |");
    sb.AppendLine();

    sb.AppendLine("## 3. Résultats par famille du Golden Dataset");
    sb.AppendLine();
    sb.AppendLine("| Catégorie de test | Nb cas | Score V1 | Score V2 | Juge V1 → V2 | Gain |");
    sb.AppendLine("|---|---|---|---|---|---|");
    foreach (var grp in rows.GroupBy(r => r.Case.Category))
    {
        double gV1 = grp.Average(x => x.ScoreV1.CompositeScore);
        double gV2 = grp.Average(x => x.ScoreV2.CompositeScore);
        double jV1 = grp.Average(x => x.ScoreV1.Judge.Score);
        double jV2 = grp.Average(x => x.ScoreV2.Judge.Score);
        sb.AppendLine($"| {grp.Key} | {grp.Count()} | {gV1:P1} | **{gV2:P1}** | {jV1:F1}/5 → **{jV2:F1}/5** | **{(gV2 - gV1):+0.0%;-0.0%;0.0%}** |");
    }
    sb.AppendLine();

    sb.AppendLine("## 4. Détail cas par cas (20 cas)");
    sb.AppendLine();
    sb.AppendLine("| ID | Catégorie | Docs attendus | Docs remontés V1 → V2 | Juge V1 → V2 | Score V1 | Score V2 |");
    sb.AppendLine("|---|---|---|---|---|---|---|");
    foreach (BenchmarkRow r in rows)
    {
        string expDocs = r.Case.ExpectedDocIds is { Length: > 0 } ? string.Join(",", r.Case.ExpectedDocIds) : "*(aucun)*";
        string retV1 = string.Join(",", r.ResV1.RetrievedDocs.Select(d => d.Id));
        string retV2 = string.Join(",", r.ResV2.RetrievedDocs.Select(d => d.Id));
        sb.AppendLine($"| {r.Case.Id} | {r.Case.Category} | `{expDocs}` | `{retV1}` → `{retV2}` | {r.ScoreV1.Judge.Score}/5 → **{r.ScoreV2.Judge.Score}/5** | {r.ScoreV1.CompositeScore:P0} | **{r.ScoreV2.CompositeScore:P0}** |");
    }
    sb.AppendLine();

    sb.AppendLine("## 5. Analyse diagnostique des gains (Retrieval vs Génération)");
    sb.AppendLine();
    foreach (BenchmarkRow r in rows.OrderByDescending(x => x.ScoreV2.CompositeScore - x.ScoreV1.CompositeScore).Take(4))
    {
        string cause = r.ScoreV1.RetrievalRecall is < 1.0
            ? "Erreur de **Retrieval** en V1 (document source manquant avec `Top-1` sur titre seul)"
            : "Erreur de **Génération / Garde-fou** en V1 (hallucination hors corpus ou consigne non respectée)";
        sb.AppendLine($"- **{r.Case.Id}** (*\"{r.Case.Question}\"*) : V1 = `{r.ScoreV1.CompositeScore:P0}` ({r.ScoreV1.Judge.Score}/5) → V2 = `{r.ScoreV2.CompositeScore:P0}` ({r.ScoreV2.Judge.Score}/5).");
        sb.AppendLine($"  - Diagnostic : {cause}.");
        sb.AppendLine($"  - Verdict Juge V1 : *{r.ScoreV1.Judge.Justification}*");
        sb.AppendLine($"  - Verdict Juge V2 : *{r.ScoreV2.Judge.Justification}*");
    }

    await File.WriteAllTextAsync(path, sb.ToString(), Encoding.UTF8);
}

static string FindProjectDir()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null)
    {
        string candidate = Path.Combine(dir.FullName, "Projet_FilRouge");
        if (Directory.Exists(candidate)) return candidate;
        dir = dir.Parent;
    }
    return Directory.GetCurrentDirectory();
}

public sealed record RagTestCase(
    string Id,
    string Category,
    string Question,
    string ExpectedAnswer,
    string[]? ExpectedDocIds = null,
    string[]? KeyFacts = null,
    string[]? MustContainAny = null,
    string[]? MustNotContainAny = null
);

public sealed record RagScore(
    double? RetrievalRecall,
    double RuleOrFactScore,
    string RuleDetail,
    double SemanticScore,
    JudgeVerdict Judge,
    double CompositeScore
);

public sealed record BenchmarkRow(
    RagTestCase Case,
    RagResult ResV1,
    RagScore ScoreV1,
    RagResult ResV2,
    RagScore ScoreV2
);
