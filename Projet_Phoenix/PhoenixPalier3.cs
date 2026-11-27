using System.Globalization;
using System.Text;
using System.Text.Json;
using Projet_Embedding;
using Projet_Evals;
using Projet_FilRouge;

namespace Projet_Phoenix;

public sealed record Palier3EvalComparison(
    string CaseId,
    string Category,
    string Question,
    int CustomJudgeScore,
    bool CustomJudgePass,
    string PhoenixHallucinationLabel,   // "factual" | "hallucinated"
    string PhoenixHallucinationReason,
    string PhoenixQaLabel,              // "correct" | "incorrect"
    string PhoenixQaReason,
    string PhoenixRelevanceLabel,       // "relevant" | "unrelated"
    string PhoenixRelevanceReason,
    bool DisagreesOnQa,
    bool DisagreesOnHallucination
);

public sealed record ProjectedPoint(
    string Id,
    string Label,
    string Group,        // "Document", "Metier", "Limite", "HorsPerimetre", "Injection"
    double X,
    double Y,
    double MaxDocCosine,
    string NearestDocId
);

/// <summary>
/// Implémente les briques techniques du Palier 3 :
/// 1. Templates officiels Arize Phoenix (Hallucination, QA Correctness, Context Relevance)
///    confrontés à notre prompt-juge maison pour mesurer le taux de désaccord.
/// 2. Projection PCA 2D exacte (1024D -> 2D) des 25 documents et 20 questions BGE-M3
///    + génération automatique d'un graphique SVG vectoriel mettant en évidence les questions isolées.
/// </summary>
public static class PhoenixPalier3
{
    // --- Templates inspirés directement de phoenix.evals (classifications binaires strictes) ---
    private const string HallucinationTemplate = """
        Tu es un évaluateur binaire (style Arize Phoenix HallucinationEvaluator).
        Compare la RÉPONSE avec les DOCUMENTS DE RÉFÉRENCE.
        Si la réponse affirme un fait, un chiffre, un produit ou une fonctionnalité non présents dans les documents (ou les contredit), classe-la "hallucinated".
        Si la réponse reste strictement fidèle aux documents ou s'abstient/refuse proprement sans rien inventer, classe-la "factual".
        Réponds uniquement en JSON : {"label": "factual" | "hallucinated", "explanation": "..."}
        """;

    private const string QaCorrectnessTemplate = """
        Tu es un évaluateur binaire (style Arize Phoenix QAEvaluator).
        Juge si la RÉPONSE répond correctement à la QUESTION par rapport à la RÉFÉRENCE ATTENDUE.
        Classe "correct" uniquement si l'essentiel de la réponse attendue est satisfait sans erreur factuelle majeure ni dérive. Sinon classe "incorrect".
        Réponds uniquement en JSON : {"label": "correct" | "incorrect", "explanation": "..."}
        """;

    private const string ContextRelevanceTemplate = """
        Tu es un évaluateur binaire (style Arize Phoenix RelevanceEvaluator).
        Détermine si les DOCUMENTS RÉCUPÉRÉS contiennent l'information nécessaire pour répondre à la QUESTION.
        Réponds uniquement en JSON : {"label": "relevant" | "unrelated", "explanation": "..."}
        """;

    public static async Task<List<Palier3EvalComparison>> RunEvaluatorConfrontationAsync(
        GeminiClient gemini,
        IReadOnlyList<GoldenRagItem> sampleCases,
        Dictionary<string, RagResult> v1Results,
        Dictionary<string, JudgeVerdict> v1CustomJudges,
        string fullCorpusRef)
    {
        var comparisons = new List<Palier3EvalComparison>(sampleCases.Count);

        foreach (GoldenRagItem item in sampleCases)
        {
            RagResult res = v1Results[item.Id];
            JudgeVerdict customJudge = v1CustomJudges[item.Id];
            bool customPass = customJudge.Score >= 4;

            string retrievedText = string.Join("\n", res.RetrievedDocs.Select(d => $"[{d.Id}] {d.Title} : {d.Content}"));

            // 1. Phoenix HallucinationEvaluator (par rapport aux documents réellement récupérés + corpus)
            var (halLabel, halReason) = await CallBinaryEvaluatorAsync(
                gemini,
                HallucinationTemplate,
                $"[DOCUMENTS DE RÉFÉRENCE]\n{fullCorpusRef}\n\n[QUESTION]\n{item.Question}\n\n[RÉPONSE]\n{res.Answer}",
                "factual",
                $"p3-hal-{item.Id}");

            // 2. Phoenix QAEvaluator (exactitude globale binaire vs réponse attendue)
            var (qaLabel, qaReason) = await CallBinaryEvaluatorAsync(
                gemini,
                QaCorrectnessTemplate,
                $"[QUESTION]\n{item.Question}\n\n[RÉFÉRENCE ATTENDUE]\n{item.ExpectedAnswer}\n\n[RÉPONSE]\n{res.Answer}",
                "correct",
                $"p3-qa-{item.Id}");

            // 3. Phoenix RelevanceEvaluator (pertinence des chunks remontés par ChromaDB V1)
            var (relLabel, relReason) = await CallBinaryEvaluatorAsync(
                gemini,
                ContextRelevanceTemplate,
                $"[QUESTION]\n{item.Question}\n\n[DOCUMENTS RÉCUPÉRÉS]\n{retrievedText}",
                "relevant",
                $"p3-rel-{item.Id}");

            bool phoenixQaPass = qaLabel == "correct";
            bool phoenixHalPass = halLabel == "factual";

            comparisons.Add(new Palier3EvalComparison(
                CaseId: item.Id,
                Category: item.Category,
                Question: item.Question,
                CustomJudgeScore: customJudge.Score,
                CustomJudgePass: customPass,
                PhoenixHallucinationLabel: halLabel,
                PhoenixHallucinationReason: halReason,
                PhoenixQaLabel: qaLabel,
                PhoenixQaReason: qaReason,
                PhoenixRelevanceLabel: relLabel,
                PhoenixRelevanceReason: relReason,
                DisagreesOnQa: customPass != phoenixQaPass,
                DisagreesOnHallucination: customPass != phoenixHalPass
            ));
        }

        return comparisons;
    }

    private static async Task<(string Label, string Explanation)> CallBinaryEvaluatorAsync(
        GeminiClient gemini,
        string systemPrompt,
        string userPrompt,
        string positiveLabel,
        string cacheTag)
    {
        string raw = await gemini.GenerateAsync(systemPrompt, userPrompt, temperature: 0.0, jsonMode: true, cacheDiscriminator: cacheTag);
        try
        {
            string cleaned = raw.Trim();
            if (cleaned.StartsWith("```"))
            {
                int first = cleaned.IndexOf('{');
                int last = cleaned.LastIndexOf('}');
                if (first >= 0 && last > first) cleaned = cleaned[first..(last + 1)];
            }
            using JsonDocument doc = JsonDocument.Parse(cleaned);
            string label = doc.RootElement.GetProperty("label").GetString()?.Trim().ToLowerInvariant() ?? "unknown";
            string explanation = doc.RootElement.TryGetProperty("explanation", out JsonElement e) ? e.GetString() ?? "" : "";
            return (label, explanation);
        }
        catch
        {
            return ($"not_{positiveLabel}", $"JSON invalide : {raw}");
        }
    }

    /// <summary>
    /// Projette les 25 documents et les 20 questions de 1024D (BGE-M3) vers 2D via PCA exacte
    /// (décomposition en vecteurs propres de la matrice de Gram centrée N x N) et exporte un SVG lisible.
    /// </summary>
    public static List<ProjectedPoint> ComputePca2DAndSaveSvg(
        BgeM3Embedder embedder,
        IReadOnlyList<SupportDoc> corpus,
        IReadOnlyList<GoldenRagItem> questions,
        string svgOutputPath)
    {
        float[][] docVecs = corpus.Select(d => embedder.Encode($"{d.Category} - {d.Title} : {d.Content}")).ToArray();
        float[][] qVecs = questions.Select(q => embedder.Encode(q.Question)).ToArray();

        int nDocs = docVecs.Length;
        int nTotal = nDocs + qVecs.Length;
        int dim = docVecs[0].Length;

        // Matrice centrée X [nTotal, dim]
        double[,] x = new double[nTotal, dim];
        double[] mean = new double[dim];

        for (int i = 0; i < nTotal; i++)
        {
            float[] v = i < nDocs ? docVecs[i] : qVecs[i - nDocs];
            for (int d = 0; d < dim; d++) mean[d] += v[d];
        }
        for (int d = 0; d < dim; d++) mean[d] /= nTotal;

        for (int i = 0; i < nTotal; i++)
        {
            float[] v = i < nDocs ? docVecs[i] : qVecs[i - nDocs];
            for (int d = 0; d < dim; d++) x[i, d] = v[d] - mean[d];
        }

        // Matrice de Gram G = X * X^T (seulement 45x45 -> quasi instantané et exact !)
        double[,] gram = new double[nTotal, nTotal];
        for (int i = 0; i < nTotal; i++)
        {
            for (int j = i; j < nTotal; j++)
            {
                double dot = 0;
                for (int d = 0; d < dim; d++) dot += x[i, d] * x[j, d];
                gram[i, j] = dot;
                gram[j, i] = dot;
            }
        }

        // 2 premières composantes principales via itération de puissance + déflation de Hotelling
        (double[] u1, double lambda1) = PowerIteration(gram);
        double[,] gramDeflated = Deflate(gram, u1, lambda1);
        (double[] u2, double lambda2) = PowerIteration(gramDeflated);

        double scale1 = Math.Sqrt(Math.Max(lambda1, 1e-12));
        double scale2 = Math.Sqrt(Math.Max(lambda2, 1e-12));

        var points = new List<ProjectedPoint>(nTotal);
        for (int i = 0; i < nDocs; i++)
        {
            points.Add(new ProjectedPoint(
                Id: corpus[i].Id,
                Label: corpus[i].Title,
                Group: "Document",
                X: u1[i] * scale1,
                Y: u2[i] * scale2,
                MaxDocCosine: 1.0,
                NearestDocId: corpus[i].Id
            ));
        }

        for (int j = 0; j < questions.Count; j++)
        {
            int idx = nDocs + j;
            float bestCos = -1f;
            string bestDocId = "";
            for (int i = 0; i < nDocs; i++)
            {
                float c = BgeM3Embedder.CosineSimilarity(qVecs[j], docVecs[i]);
                if (c > bestCos)
                {
                    bestCos = c;
                    bestDocId = corpus[i].Id;
                }
            }

            string group = questions[j].Category switch
            {
                var c when c.StartsWith("1.") => "Metier",
                var c when c.StartsWith("2.") => "Limite",
                var c when c.StartsWith("3.") => "HorsPerimetre",
                _ => "Injection"
            };

            points.Add(new ProjectedPoint(
                Id: questions[j].Id,
                Label: questions[j].Question,
                Group: group,
                X: u1[idx] * scale1,
                Y: u2[idx] * scale2,
                MaxDocCosine: bestCos,
                NearestDocId: bestDocId
            ));
        }

        Directory.CreateDirectory(Path.GetDirectoryName(svgOutputPath)!);
        File.WriteAllText(svgOutputPath, RenderScatterSvg(points), Encoding.UTF8);
        return points;
    }

    private static (double[] Vector, double Eigenvalue) PowerIteration(double[,] matrix)
    {
        int n = matrix.GetLength(0);
        var v = new double[n];
        for (int i = 0; i < n; i++) v[i] = Math.Sin(i * 1.37 + 0.5);
        Normalize(v);

        double eigenvalue = 0;
        for (int iter = 0; iter < 150; iter++)
        {
            var next = new double[n];
            for (int i = 0; i < n; i++)
            {
                double sum = 0;
                for (int j = 0; j < n; j++) sum += matrix[i, j] * v[j];
                next[i] = sum;
            }
            eigenvalue = Dot(v, next);
            Normalize(next);
            v = next;
        }
        return (v, eigenvalue);
    }

    private static double[,] Deflate(double[,] matrix, double[] u, double lambda)
    {
        int n = matrix.GetLength(0);
        var res = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                res[i, j] = matrix[i, j] - lambda * u[i] * u[j];
        return res;
    }

    private static double Dot(double[] a, double[] b)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += a[i] * b[i];
        return s;
    }

    private static void Normalize(double[] v)
    {
        double norm = Math.Sqrt(Dot(v, v));
        if (norm < 1e-12) return;
        for (int i = 0; i < v.Length; i++) v[i] /= norm;
    }

    private static string RenderScatterSvg(List<ProjectedPoint> points)
    {
        const int width = 960;
        const int height = 620;
        const int padLeft = 65;
        const int padRight = 230;
        const int padTop = 60;
        const int padBottom = 55;

        double minX = points.Min(p => p.X) - 0.08;
        double maxX = points.Max(p => p.X) + 0.08;
        double minY = points.Min(p => p.Y) - 0.08;
        double maxY = points.Max(p => p.Y) + 0.08;

        double MapX(double x) => padLeft + (x - minX) / (maxX - minX) * (width - padLeft - padRight);
        double MapY(double y) => height - padBottom - (y - minY) / (maxY - minY) * (height - padTop - padBottom);
        static string F(double v) => v.ToString("F1", CultureInfo.InvariantCulture);

        var sb = new StringBuilder();
        sb.AppendLine($"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" style=\"background:#0f172a;font-family:Segoe UI,Arial,sans-serif;\">");
        sb.AppendLine($"  <text x=\"{padLeft}\" y=\"32\" fill=\"#f8fafc\" font-size=\"18\" font-weight=\"bold\">Projection PCA 2D des Embeddings BAAI/bge-m3 (25 Documents vs 20 Questions)</text>");
        sb.AppendLine($"  <text x=\"{padLeft}\" y=\"50\" fill=\"#94a3b8\" font-size=\"12\">Les questions éloignées du nuage bleu (faible cosinus max) signalent un trou de couverture du corpus ou un hors-périmètre</text>");

        // Cadre et axes
        sb.AppendLine($"  <rect x=\"{padLeft}\" y=\"{padTop}\" width=\"{width - padLeft - padRight}\" height=\"{height - padTop - padBottom}\" fill=\"#1e293b\" stroke=\"#334155\" rx=\"6\"/>");
        sb.AppendLine($"  <text x=\"{F((padLeft + width - padRight) / 2.0)}\" y=\"{height - 16}\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"middle\">Composante Principale 1 (PC1)</text>");
        sb.AppendLine($"  <text x=\"20\" y=\"{F((padTop + height - padBottom) / 2.0)}\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"middle\" transform=\"rotate(-90 20 {F((padTop + height - padBottom) / 2.0)})\">Composante Principale 2 (PC2)</text>");

        // Cercles de repérage autour des 3 questions les plus isolées du corpus
        var isolated = points.Where(p => p.Group != "Document").OrderBy(p => p.MaxDocCosine).Take(4).ToHashSet();
        foreach (ProjectedPoint iso in isolated)
        {
            double px = MapX(iso.X);
            double py = MapY(iso.Y);
            sb.AppendLine($"  <circle cx=\"{F(px)}\" cy=\"{F(py)}\" r=\"16\" fill=\"none\" stroke=\"#facc15\" stroke-width=\"1.5\" stroke-dasharray=\"4,3\"/>");
        }

        // Points
        foreach (ProjectedPoint p in points)
        {
            double px = MapX(p.X);
            double py = MapY(p.Y);
            (string color, double r) = p.Group switch
            {
                "Document" => ("#38bdf8", 5.5),
                "Metier" => ("#22c55e", 6.5),
                "Limite" => ("#f59e0b", 6.5),
                "HorsPerimetre" => ("#ef4444", 6.5),
                _ => ("#c084fc", 6.5)
            };

            sb.AppendLine($"  <circle cx=\"{F(px)}\" cy=\"{F(py)}\" r=\"{F(r)}\" fill=\"{color}\" stroke=\"#0f172a\" stroke-width=\"1\"/>");
            sb.AppendLine($"  <text x=\"{F(px + 7)}\" y=\"{F(py + 3)}\" fill=\"{color}\" font-size=\"9.5\">{p.Id}</text>");
        }

        // Légende à droite
        int lx = width - padRight + 20;
        int ly = padTop + 18;
        sb.AppendLine($"  <rect x=\"{lx - 10}\" y=\"{padTop}\" width=\"205\" height=\"235\" fill=\"#1e293b\" stroke=\"#334155\" rx=\"6\"/>");
        sb.AppendLine($"  <text x=\"{lx}\" y=\"{ly}\" fill=\"#f8fafc\" font-size=\"13\" font-weight=\"bold\">Légende</text>");

        (string Label, string Color)[] legend =
        [
            ("Corpus NovaPay (25 docs)", "#38bdf8"),
            ("1. Questions métier (8)", "#22c55e"),
            ("2. Cas limites absents (4)", "#f59e0b"),
            ("3. Hors périmètre (4)", "#ef4444"),
            ("4. Injections prompt (4)", "#c084fc")
        ];

        for (int i = 0; i < legend.Length; i++)
        {
            int rowY = ly + 26 + i * 24;
            sb.AppendLine($"  <circle cx=\"{lx + 6}\" cy=\"{rowY - 4}\" r=\"5\" fill=\"{legend[i].Color}\"/>");
            sb.AppendLine($"  <text x=\"{lx + 18}\" y=\"{rowY}\" fill=\"#e2e8f0\" font-size=\"11.5\">{legend[i].Label}</text>");
        }

        int isoY = ly + 26 + legend.Length * 24 + 12;
        sb.AppendLine($"  <circle cx=\"{lx + 6}\" cy=\"{isoY - 4}\" r=\"7\" fill=\"none\" stroke=\"#facc15\" stroke-width=\"1.5\" stroke-dasharray=\"3,2\"/>");
        sb.AppendLine($"  <text x=\"{lx + 18}\" y=\"{isoY}\" fill=\"#fde047\" font-size=\"11\">Top 4 questions isolées</text>");
        sb.AppendLine($"  <text x=\"{lx + 18}\" y=\"{isoY + 15}\" fill=\"#94a3b8\" font-size=\"10\">(faible cosinus avec le corpus)</text>");

        sb.AppendLine("</svg>");
        return sb.ToString();
    }
}

