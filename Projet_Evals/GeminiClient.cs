using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Projet_Evals;

/// <summary>
/// Client HTTP léger pour Google Gemini (gemini-3.5-flash-lite) avec :
/// 1) Régulation automatique à <= 14 requêtes/min (évite le quota gratuit de 15 RPM)
/// 2) Retry automatique en cas de code HTTP 429 / 503
/// 3) Cache disque local (dans models/eval_cache.json, hors Git) pour ne pas gaspiller le quota journalier (500 RPD)
/// </summary>
public sealed class GeminiClient : IDisposable
{
    private const int MinIntervalMs = 4300; // ~13.9 req/min max -> sous la limite des 15 req/min
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMinutes(2) };
    private readonly string _apiKey;
    private readonly string _model;
    private readonly bool _useCache;
    private readonly string _cachePath;
    private readonly Dictionary<string, string> _cache;
    private DateTime _lastCallUtc = DateTime.MinValue;

    public int LiveApiCalls { get; private set; }
    public int CacheHits { get; private set; }

    public GeminiClient(string defaultModel = "gemini-3.5-flash-lite", bool useCache = true)
    {
        _apiKey = GetEnvVar("GEMINI_API_KEY")
            ?? throw new InvalidOperationException(
                "Variable d'environnement GEMINI_API_KEY introuvable. Définissez-la avant de lancer Projet_Evals.");

        _model = GetEnvVar("GEMINI_MODEL") ?? defaultModel;
        _useCache = useCache;

        string cacheDir = Path.Combine(FindRepoRoot(), "models");
        Directory.CreateDirectory(cacheDir);
        _cachePath = Path.Combine(cacheDir, "eval_cache.json");

        _cache = _useCache && File.Exists(_cachePath)
            ? JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(_cachePath)) ?? []
            : [];
    }

    public async Task<string> GenerateAsync(
        string systemInstruction,
        string userPrompt,
        double temperature = 0.2,
        bool jsonMode = false,
        string cacheDiscriminator = "default")
    {
        string cacheKey = ComputeCacheKey(_model, systemInstruction, userPrompt, temperature, jsonMode, cacheDiscriminator);
        if (_useCache && _cache.TryGetValue(cacheKey, out string? cachedResponse))
        {
            CacheHits++;
            return cachedResponse;
        }

        // Respect strict du quota 15 requêtes / minute
        TimeSpan elapsed = DateTime.UtcNow - _lastCallUtc;
        if (elapsed.TotalMilliseconds < MinIntervalMs)
        {
            int waitMs = MinIntervalMs - (int)elapsed.TotalMilliseconds;
            await Task.Delay(waitMs);
        }

        string url = $"https://generativelanguage.googleapis.com/v1beta/models/{_model}:generateContent?key={_apiKey}";

        var generationConfig = new Dictionary<string, object>
        {
            ["temperature"] = temperature,
            ["maxOutputTokens"] = 1024
        };
        if (jsonMode)
        {
            generationConfig["responseMimeType"] = "application/json";
        }

        var payload = new
        {
            system_instruction = new
            {
                parts = new[] { new { text = systemInstruction } }
            },
            contents = new[]
            {
                new
                {
                    role = "user",
                    parts = new[] { new { text = userPrompt } }
                }
            },
            generationConfig
        };

        for (int attempt = 1; attempt <= 4; attempt++)
        {
            _lastCallUtc = DateTime.UtcNow;
            LiveApiCalls++;

            using HttpResponseMessage resp = await _http.PostAsJsonAsync(url, payload);
            string body = await resp.Content.ReadAsStringAsync();

            if (resp.StatusCode is HttpStatusCode.TooManyRequests or HttpStatusCode.ServiceUnavailable)
            {
                int backoffSec = 15 * attempt;
                Console.WriteLine($"  [Quota API {resp.StatusCode}] Pause de {backoffSec}s avant nouvel essai ({attempt}/4)...");
                await Task.Delay(TimeSpan.FromSeconds(backoffSec));
                continue;
            }

            if (!resp.IsSuccessStatusCode)
            {
                throw new HttpRequestException($"Erreur Gemini ({resp.StatusCode}) : {body}");
            }

            using JsonDocument doc = JsonDocument.Parse(body);
            string text = doc.RootElement
                .GetProperty("candidates")[0]
                .GetProperty("content")
                .GetProperty("parts")[0]
                .GetProperty("text")
                .GetString()?
                .Trim() ?? string.Empty;

            if (_useCache)
            {
                _cache[cacheKey] = text;
                await File.WriteAllTextAsync(_cachePath, JsonSerializer.Serialize(_cache, new JsonSerializerOptions { WriteIndented = true }));
            }

            return text;
        }

        throw new TimeoutException("Échec après 4 tentatives suite aux limites de taux Gemini.");
    }

    private static string? GetEnvVar(string name) =>
        Environment.GetEnvironmentVariable(name, EnvironmentVariableTarget.Process)
        ?? Environment.GetEnvironmentVariable(name, EnvironmentVariableTarget.User)
        ?? Environment.GetEnvironmentVariable(name, EnvironmentVariableTarget.Machine);

    private static string ComputeCacheKey(params object[] parts)
    {
        byte[] bytes = SHA256.HashData(Encoding.UTF8.GetBytes(string.Join("||", parts)));
        return Convert.ToHexString(bytes)[..24];
    }

    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "Projet_Embeddings_and_Evals.slnx")))
                return dir.FullName;
            dir = dir.Parent;
        }
        return Directory.GetCurrentDirectory();
    }

    public void Dispose() => _http.Dispose();
}

