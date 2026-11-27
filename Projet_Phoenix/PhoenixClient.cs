using System.Net.Http.Json;
using System.Text.Json;

namespace Projet_Phoenix;

public sealed record PhoenixExample(string Id, string CaseId);

/// <summary>
/// Client HTTP pour l'API REST d'Arize Phoenix (http://localhost:6006) :
/// gère l'upload du Golden Dataset, la création des Experiments et l'envoi des évaluations (Palier 2).
/// </summary>
public sealed class PhoenixClient(string baseUrl = "http://localhost:6006") : IDisposable
{
    private readonly HttpClient _http = new() { BaseAddress = new Uri(baseUrl) };

    public async Task<(string DatasetId, Dictionary<string, string> ExampleIdsByCaseId)> UploadGoldenDatasetAsync(
        string datasetName,
        IReadOnlyList<GoldenRagItem> items)
    {
        var payload = new
        {
            action = "create",
            name = datasetName,
            description = "Golden dataset NovaPay (20 cas : métier RAG, cas limites, hors périmètre, injections)",
            inputs = items.Select(i => new { id = i.Id, category = i.Category, question = i.Question }).ToArray(),
            outputs = items.Select(i => new { expected_answer = i.ExpectedAnswer }).ToArray(),
            metadata = items.Select(i => new { case_id = i.Id, category = i.Category }).ToArray()
        };

        using HttpResponseMessage resp = await _http.PostAsJsonAsync("/v1/datasets/upload?sync=true", payload);
        string body = await resp.Content.ReadAsStringAsync();

        string datasetId;
        if (resp.StatusCode == System.Net.HttpStatusCode.Conflict)
        {
            // Le dataset existe déjà dans Phoenix : on récupère son ID par son nom
            datasetId = await GetDatasetIdByNameAsync(datasetName);
        }
        else
        {
            resp.EnsureSuccessStatusCode();
            using JsonDocument doc = JsonDocument.Parse(body);
            datasetId = doc.RootElement.GetProperty("data").GetProperty("dataset_id").GetString()!;
        }

        Dictionary<string, string> exampleMap = await GetExamplesMapAsync(datasetId);
        return (datasetId, exampleMap);
    }

    public async Task<string> CreateExperimentAsync(string datasetId, string name, string description)
    {
        var payload = new { name, description, repetitions = 1 };
        using HttpResponseMessage resp = await _http.PostAsJsonAsync($"/v1/datasets/{datasetId}/experiments", payload);
        resp.EnsureSuccessStatusCode();

        using JsonDocument doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        return doc.RootElement.GetProperty("data").GetProperty("id").GetString()!;
    }

    public async Task<string> RecordExperimentRunAsync(
        string experimentId,
        string datasetExampleId,
        string answer,
        DateTimeOffset startTime,
        DateTimeOffset endTime,
        string? traceId)
    {
        var payload = new
        {
            dataset_example_id = datasetExampleId,
            output = new { answer },
            repetition_number = 1,
            start_time = startTime.ToString("O"),
            end_time = endTime.ToString("O"),
            trace_id = traceId
        };

        using HttpResponseMessage resp = await _http.PostAsJsonAsync($"/v1/experiments/{experimentId}/runs", payload);
        resp.EnsureSuccessStatusCode();

        using JsonDocument doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        return doc.RootElement.GetProperty("data").GetProperty("id").GetString()!;
    }

    public async Task RecordEvaluationAsync(
        string experimentRunId,
        string metricName,
        string annotatorKind,
        double score,
        string label,
        string explanation,
        DateTimeOffset startTime,
        DateTimeOffset endTime,
        string? traceId)
    {
        var payload = new
        {
            experiment_run_id = experimentRunId,
            name = metricName,
            annotator_kind = annotatorKind,
            start_time = startTime.ToString("O"),
            end_time = endTime.ToString("O"),
            result = new
            {
                score,
                label,
                explanation
            },
            trace_id = traceId
        };

        using HttpResponseMessage resp = await _http.PostAsJsonAsync("/v1/experiment_evaluations", payload);
        resp.EnsureSuccessStatusCode();
    }

    private async Task<string> GetDatasetIdByNameAsync(string datasetName)
    {
        using HttpResponseMessage resp = await _http.GetAsync("/v1/datasets");
        resp.EnsureSuccessStatusCode();
        using JsonDocument doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        foreach (JsonElement item in doc.RootElement.GetProperty("data").EnumerateArray())
        {
            if (item.GetProperty("name").GetString() == datasetName)
                return item.GetProperty("id").GetString()!;
        }
        throw new InvalidOperationException($"Dataset '{datasetName}' introuvable dans Phoenix.");
    }

    private async Task<Dictionary<string, string>> GetExamplesMapAsync(string datasetId)
    {
        using HttpResponseMessage resp = await _http.GetAsync($"/v1/datasets/{datasetId}/examples");
        resp.EnsureSuccessStatusCode();

        using JsonDocument doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        var map = new Dictionary<string, string>();
        foreach (JsonElement ex in doc.RootElement.GetProperty("data").GetProperty("examples").EnumerateArray())
        {
            string exId = ex.GetProperty("id").GetString()!;
            string caseId = ex.GetProperty("input").GetProperty("id").GetString()!;
            map[caseId] = exId;
        }
        return map;
    }

    public void Dispose() => _http.Dispose();
}

public sealed record GoldenRagItem(
    string Id,
    string Category,
    string Question,
    string ExpectedAnswer,
    string[]? ExpectedDocIds = null,
    string[]? KeyFacts = null,
    string[]? MustContainAny = null,
    string[]? MustNotContainAny = null
);

