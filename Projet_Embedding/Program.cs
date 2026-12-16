using System.Text;
using System.Text.Json;
using Projet_Embedding;

Console.OutputEncoding = Encoding.UTF8;

Console.WriteLine("======================================================================");
Console.WriteLine("   PARTIE 1 — EMBEDDINGS (BAAI/bge-m3) & CHROMADB                     ");
Console.WriteLine("======================================================================\n");

using BgeM3Embedder embedder = await BgeM3Embedder.CreateAsync();

// =====================================================================
// EXERCICE 1 : Vérifier les 3 paires de phrases annoncées dans le sujet
// =====================================================================
Console.WriteLine("[1/3] Similarité cosinus — Paires de référence");

(string Label, string PhraseA, string PhraseB, string Attendu)[] pairesSujet =
[
    ("Même sens   ", "Le chat dort sur le canapé", "Le chien fait la sieste sur le sofa", "≈ 0,80"),
    ("Hors-sujet  ", "Le chat dort sur le canapé", "La bourse a chuté de 3% aujourd'hui", "≈ 0,05"),
    ("Négation    ", "J'adore ce film", "Je n'adore pas ce film", "≈ 0,75")
];

foreach (var (label, a, b, attendu) in pairesSujet)
{
    float cos = BgeM3Embedder.CosineSimilarity(embedder.Encode(a), embedder.Encode(b));
    Console.WriteLine($"  {label} | {cos:F4} (sujet {attendu}) | \"{a}\" <-> \"{b}\"");
}

// =====================================================================
// EXERCICE 2 : Paires qui trompent le modèle (mots proches, sens opposé)
// =====================================================================
Console.WriteLine("\n[2/3] Phrases pièges — Sens opposé, cosinus élevé");

(string Label, string PhraseA, string PhraseB)[] pairesPieges =
[
    (
        "Inversion S/O ",
        "Le client a remboursé la banque avant la date limite",
        "La banque a remboursé le client avant la date limite"
    ),
    (
        "Permut. 'sans'",
        "Ce médicament soulage la migraine sans provoquer de nausées",
        "Ce médicament provoque des nausées sans soulager la migraine"
    )
];

foreach (var (label, a, b) in pairesPieges)
{
    float cos = BgeM3Embedder.CosineSimilarity(embedder.Encode(a), embedder.Encode(b));
    Console.WriteLine($"  {label} | {cos:F4} | \"{a}\"");
    Console.WriteLine($"                 |        | \"{b}\"");
}

// =====================================================================
// EXERCICE 3 : Indexer 20 FAQ dans ChromaDB vs Recherche par mots-clés
// =====================================================================
string faqPath = Path.Combine(AppContext.BaseDirectory, "faq.json");
List<FaqItem> faqs = JsonSerializer.Deserialize<List<FaqItem>>(await File.ReadAllTextAsync(faqPath))!;

float[][] faqVectors = faqs.Select(f => embedder.Encode($"{f.Question} {f.Answer}")).ToArray();

using var chroma = new ChromaClient("http://localhost:8000");
string collectionId = await chroma.ResetCollectionAsync("faq_support");
await chroma.AddFaqItemsAsync(collectionId, faqs, faqVectors);

const string userQuery = "je veux annuler mon abonnement";
Console.WriteLine($"\n[3/3] Recherche sur {faqs.Count} FAQ (ChromaDB) — Requête : \"{userQuery}\"");

IReadOnlyList<SearchHit> semanticHits = await chroma.QueryAsync(collectionId, embedder.Encode(userQuery), topK: 3);
Console.WriteLine("  Sémantique (ChromaDB + BGE-M3) :");
for (int i = 0; i < semanticHits.Count; i++)
{
    SearchHit hit = semanticHits[i];
    Console.WriteLine($"    #{i + 1} [{hit.Score:F4}] ({hit.Id}) {hit.Question}");
}

List<SearchHit> keywordHits = KeywordSearch(userQuery, faqs, topK: 3);
Console.WriteLine("  Mots-clés (correspondance exacte) :");
for (int i = 0; i < keywordHits.Count; i++)
{
    SearchHit hit = keywordHits[i];
    Console.WriteLine($"    #{i + 1} [{hit.Score,5:P0}] ({hit.Id}) {hit.Question}");
}

// --- Méthode locale pour la recherche par mots-clés naïve ---
static List<SearchHit> KeywordSearch(string query, IReadOnlyList<FaqItem> items, int topK)
{
    char[] separators = [' ', '\'', ',', '?', '.', '!', ';', ':', '-'];
    HashSet<string> queryWords = query.ToLowerInvariant()
        .Split(separators, StringSplitOptions.RemoveEmptyEntries)
        .Where(w => w.Length > 1)
        .ToHashSet();

    return items
        .Select(item =>
        {
            string fullText = $"{item.Question} {item.Answer}".ToLowerInvariant();
            HashSet<string> docWords = fullText
                .Split(separators, StringSplitOptions.RemoveEmptyEntries)
                .ToHashSet();

            int commonCount = queryWords.Count(docWords.Contains);
            float ratio = (float)commonCount / queryWords.Count;
            return new SearchHit(item.Id, item.Question, item.Answer, ratio);
        })
        .OrderByDescending(h => h.Score)
        .Take(topK)
        .ToList();
}

public sealed record FaqItem(string Id, string Category, string Question, string Answer);
