using System.Text;
using System.Text.Json;
using Projet_Embedding;

Console.OutputEncoding = Encoding.UTF8;

Console.WriteLine("======================================================================");
Console.WriteLine("   PARTIE 1 — EMBEDDINGS & RECHERCHE SÉMANTIQUE (all-MiniLM-L6-v2)    ");
Console.WriteLine("======================================================================\n");

using MiniLmEmbedder embedder = await MiniLmEmbedder.CreateAsync();

// =====================================================================
// EXERCICE 1 : Vérifier les 3 paires de phrases annoncées dans le sujet
// =====================================================================
Console.WriteLine("--- EXERCICE 1 : Similarité cosinus des 3 paires du sujet ---\n");

(string PhraseA, string PhraseB, string Attendu)[] pairesSujet =
[
    ("Le chat dort sur le canapé", "Le chien fait la sieste sur le sofa", "≈ 0.80 (même sens)"),
    ("Le chat dort sur le canapé", "La bourse a chuté de 3% aujourd'hui", "≈ 0.05 (rien à voir)"),
    ("J'adore ce film", "Je n'adore pas ce film", "≈ 0.75 (piège de la négation)")
];

foreach (var (a, b, attendu) in pairesSujet)
{
    float cos = MiniLmEmbedder.CosineSimilarity(embedder.Encode(a), embedder.Encode(b));
    Console.WriteLine($"  A : \"{a}\"");
    Console.WriteLine($"  B : \"{b}\"");
    Console.WriteLine($"  -> Cosinus mesuré : {cos:F4}   | Sujet : {attendu}\n");
}

// =====================================================================
// EXERCICE 2 : Paires qui trompent le modèle (mots proches, sens opposé)
// =====================================================================
Console.WriteLine("--- EXERCICE 2 : Phrases pièges qui trompent all-MiniLM-L6-v2 ---\n");

(string PhraseA, string PhraseB, string Piege)[] pairesPieges =
[
    (
        "Le client a remboursé la banque avant la date limite",
        "La banque a remboursé le client avant la date limite",
        "Inversion sujet/objet : exactement les mêmes mots, mais l'argent va dans le sens inverse"
    ),
    (
        "Ce médicament soulage la migraine sans provoquer de nausées",
        "Ce médicament provoque des nausées sans soulager la migraine",
        "Permutation autour de 'sans' : un remède efficace devient un effet secondaire pur"
    )
];

foreach (var (a, b, piege) in pairesPieges)
{
    float cos = MiniLmEmbedder.CosineSimilarity(embedder.Encode(a), embedder.Encode(b));
    Console.WriteLine($"  A : \"{a}\"");
    Console.WriteLine($"  B : \"{b}\"");
    Console.WriteLine($"  -> Cosinus mesuré : {cos:F4} (TRÈS ÉLEVÉ alors que le sens est opposé !)");
    Console.WriteLine($"  -> Explication    : {piege}\n");
}

// =====================================================================
// EXERCICE 3 : Indexer 20 FAQ dans ChromaDB vs Recherche par mots-clés
// =====================================================================
Console.WriteLine("--- EXERCICE 3 : Indexation de 20 FAQ dans ChromaDB vs Mots-clés ---\n");

string faqPath = Path.Combine(AppContext.BaseDirectory, "faq.json");
List<FaqItem> faqs = JsonSerializer.Deserialize<List<FaqItem>>(await File.ReadAllTextAsync(faqPath))!;

// 1. Calcul des 20 vecteurs (Question + Réponse) avec all-MiniLM-L6-v2 et envoi dans ChromaDB
float[][] faqVectors = faqs.Select(f => embedder.Encode($"{f.Question} {f.Answer}")).ToArray();

using var chroma = new ChromaClient("http://localhost:8000");
string collectionId = await chroma.ResetCollectionAsync("faq_support");
await chroma.AddFaqItemsAsync(collectionId, faqs, faqVectors);

Console.WriteLine($"[ChromaDB] {faqs.Count} questions indexées dans la collection 'faq_support' (id: {collectionId}).\n");

const string userQuery = "je veux annuler mon abonnement";
Console.WriteLine($"Requête utilisateur : \"{userQuery}\"\n");

// A. Recherche vectorielle sémantique via ChromaDB
IReadOnlyList<SearchHit> semanticHits = await chroma.QueryAsync(collectionId, embedder.Encode(userQuery), topK: 3);

Console.WriteLine("1) Top 3 — Recherche SÉMANTIQUE (ChromaDB + all-MiniLM-L6-v2) :");
for (int i = 0; i < semanticHits.Count; i++)
{
    SearchHit hit = semanticHits[i];
    Console.WriteLine($"   #{i + 1} [Cosinus: {hit.Score:F4}] ({hit.Id}) {hit.Question}");
    Console.WriteLine($"       Réponse : {hit.Answer}");
}

// B. Recherche lexicale par mots-clés (proportion de mots de la requête présents dans la FAQ)
List<SearchHit> keywordHits = KeywordSearch(userQuery, faqs, topK: 3);

Console.WriteLine("\n2) Top 3 — Recherche par MOTS-CLÉS simple (correspondance exacte des termes) :");
for (int i = 0; i < keywordHits.Count; i++)
{
    SearchHit hit = keywordHits[i];
    Console.WriteLine($"   #{i + 1} [Mots communs: {hit.Score:P0}] ({hit.Id}) {hit.Question}");
    Console.WriteLine($"       Réponse : {hit.Answer}");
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
