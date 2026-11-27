using System.Numerics.Tensors;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace Projet_Embedding;

/// <summary>
/// Charge et exécute localement le modèle sentence-transformers/all-MiniLM-L6-v2 (ONNX).
/// Télécharge automatiquement model.onnx et vocab.txt au premier lancement.
/// </summary>
public sealed class MiniLmEmbedder : IDisposable
{
    private const string ModelUrl = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx";
    private const string VocabUrl = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/vocab.txt";
    private const int EmbeddingDimension = 384;

    private readonly InferenceSession _session;
    private readonly BertTokenizer _tokenizer;

    private MiniLmEmbedder(InferenceSession session, BertTokenizer tokenizer)
    {
        _session = session;
        _tokenizer = tokenizer;
    }

    public static async Task<MiniLmEmbedder> CreateAsync()
    {
        string modelDir = Path.Combine(FindRepoRoot(), "models", "all-MiniLM-L6-v2");
        Directory.CreateDirectory(modelDir);

        string onnxPath = Path.Combine(modelDir, "model.onnx");
        string vocabPath = Path.Combine(modelDir, "vocab.txt");

        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(5) };
        await EnsureFileDownloadedAsync(http, ModelUrl, onnxPath, "model.onnx (~90 Mo)");
        await EnsureFileDownloadedAsync(http, VocabUrl, vocabPath, "vocab.txt");

        // all-MiniLM-L6-v2 utilise un vocabulaire BERT uncased (minuscules + suppression des accents)
        var options = new BertOptions
        {
            LowerCaseBeforeTokenization = true,
            RemoveNonSpacingMarks = true
        };

        var tokenizer = await BertTokenizer.CreateAsync(vocabPath, options);
        var session = new InferenceSession(onnxPath);

        return new MiniLmEmbedder(session, tokenizer);
    }

    /// <summary>
    /// Transforme un texte en vecteur normalisé de dimension 384 (identique à sentence-transformers).
    /// </summary>
    public float[] Encode(string text)
    {
        // 1. Tokenisation BERT : ajoute [CLS] au début et [SEP] à la fin (tronqué à 256 tokens max)
        IReadOnlyList<int> rawIds = _tokenizer.EncodeToIds(text);
        IReadOnlyList<int> tokenIds = _tokenizer.BuildInputsWithSpecialTokens(rawIds.Take(254).ToList());
        int seqLen = tokenIds.Count;

        // 2. Préparation des 3 tenseurs attendus par le graphe ONNX [batch=1, seqLen]
        var inputIds = new DenseTensor<long>([1, seqLen]);
        var attentionMask = new DenseTensor<long>([1, seqLen]);
        var tokenTypeIds = new DenseTensor<long>([1, seqLen]);

        for (int i = 0; i < seqLen; i++)
        {
            inputIds[0, i] = tokenIds[i];
            attentionMask[0, i] = 1L;
            tokenTypeIds[0, i] = 0L;
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask),
            NamedOnnxValue.CreateFromTensor("token_type_ids", tokenTypeIds)
        };

        // 3. Inférence ONNX -> sortie last_hidden_state de forme [1, seqLen, 384]
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
        Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> tokenEmbeddings = results[0].AsTensor<float>();

        // 4. Mean Pooling : moyenne des vecteurs de tous les tokens actifs
        var pooled = new float[EmbeddingDimension];
        for (int t = 0; t < seqLen; t++)
        {
            for (int d = 0; d < EmbeddingDimension; d++)
            {
                pooled[d] += tokenEmbeddings[0, t, d];
            }
        }

        TensorPrimitives.Divide(pooled, seqLen, pooled);

        // 5. Normalisation L2 (pour que la norme du vecteur vaille 1)
        float norm = TensorPrimitives.Norm(pooled);
        if (norm > 1e-12f)
        {
            TensorPrimitives.Divide(pooled, norm, pooled);
        }

        return pooled;
    }

    public static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        => TensorPrimitives.CosineSimilarity(a, b);

    private static async Task EnsureFileDownloadedAsync(HttpClient http, string url, string destinationPath, string label)
    {
        if (File.Exists(destinationPath) && new FileInfo(destinationPath).Length > 0)
            return;

        Console.WriteLine($"[ Téléchargement initial ] Récupération de {label} depuis Hugging Face...");
        string tempPath = destinationPath + ".download";

        using HttpResponseMessage response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead);
        response.EnsureSuccessStatusCode();

        await using (Stream remoteStream = await response.Content.ReadAsStreamAsync())
        await using (FileStream localStream = File.Create(tempPath))
        {
            await remoteStream.CopyToAsync(localStream);
        }

        File.Move(tempPath, destinationPath, overwrite: true);
        Console.WriteLine($"[ OK ] {label} enregistré dans {destinationPath}");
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

    public void Dispose() => _session.Dispose();
}
