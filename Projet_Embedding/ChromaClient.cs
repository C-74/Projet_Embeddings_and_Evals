using System.Net.Http.Json;
using System.Text.Json;

namespace Projet_Embedding;

public sealed record SearchHit(string Id, string Question, string Answer, float Score);

/// <summary>
/// Client HTTP minimaliste pour l'API REST v2 de ChromaDB (Docker sur localhost:8000).
/// </summary>
public sealed class ChromaClient(string baseUrl = "http://localhost:8000") : IDisposable
{
    private const string CollectionsPath = "/api/v2/tenants/default_tenant/databases/default_database/collections";
    private readonly HttpClient _http = new() { BaseAddress = new Uri(baseUrl) };

    public async Task<string> ResetCollectionAsync(string collectionName)
    {
        // Supprime l'ancienne collection si elle existe déjà (pour un TP 100% reproductible)
        await _http.DeleteAsync($"{CollectionsPath}/{collectionName}");

        var createPayload = new
        {
            name = collectionName,
            get_or_create = true,
            configuration = new
            {
                hnsw = new { space = "cosine" }
            }
        };

        using HttpResponseMessage resp = await _http.PostAsJsonAsync(CollectionsPath, createPayload);
        resp.EnsureSuccessStatusCode();

        using JsonDocument doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        return doc.RootElement.GetProperty("id").GetString()!;
    }

    public async Task AddFaqItemsAsync(string collectionId, IReadOnlyList<FaqItem> items, float[][] embeddings)
    {
        var payload = new
        {
            ids = items.Select(x => x.Id).ToArray(),
            embeddings = embeddings,
            documents = items.Select(x => $"{x.Question} — {x.Answer}").ToArray(),
            metadatas = items.Select(x => new Dictionary<string, object>
            {
                ["question"] = x.Question,
                ["answer"] = x.Answer,
                ["category"] = x.Category
            }).ToArray()
        };

        using HttpResponseMessage resp = await _http.PostAsJsonAsync($"{CollectionsPath}/{collectionId}/add", payload);
        resp.EnsureSuccessStatusCode();
    }

    public async Task<IReadOnlyList<SearchHit>> QueryAsync(string collectionId, float[] queryEmbedding, int topK = 3)
    {
        var payload = new
        {
            query_embeddings = new[] { queryEmbedding },
            n_results = topK,
            include = new[] { "documents", "metadatas", "distances" }
        };

        using HttpResponseMessage resp = await _http.PostAsJsonAsync($"{CollectionsPath}/{collectionId}/query", payload);
        resp.EnsureSuccessStatusCode();

        using JsonDocument doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        JsonElement root = doc.RootElement;

        JsonElement ids = root.GetProperty("ids")[0];
        JsonElement docs = root.GetProperty("documents")[0];
        JsonElement metas = root.GetProperty("metadatas")[0];
        JsonElement distances = root.GetProperty("distances")[0];

        var hits = new List<SearchHit>(ids.GetArrayLength());
        for (int i = 0; i < ids.GetArrayLength(); i++)
        {
            float distance = distances[i].GetSingle();
            // En espace cosinus Chroma : distance = 1 - similarité_cosinus
            float similarity = 1f - distance;

            hits.Add(new SearchHit(
                Id: ids[i].GetString()!,
                Question: metas[i].GetProperty("question").GetString()!,
                Answer: metas[i].GetProperty("answer").GetString()!,
                Score: similarity
            ));
        }

        return hits;
    }

    public void Dispose() => _http.Dispose();
}

