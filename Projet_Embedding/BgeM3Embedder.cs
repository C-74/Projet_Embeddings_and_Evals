using System.Numerics.Tensors;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace Projet_Embedding;

/// <summary>
/// Charge et exécute localement le modèle multilingue BAAI/bge-m3 (ONNX quantifié INT8).
/// Télécharge automatiquement model_quantized.onnx et sentencepiece.bpe.model au premier lancement.
/// </summary>
public sealed class BgeM3Embedder : IDisposable
{
    private const string ModelUrl = "https://huggingface.co/onnx-community/bge-m3-ONNX/resolve/main/onnx/model_quantized.onnx";
    private const string TokenizerUrl = "https://huggingface.co/BAAI/bge-m3/resolve/main/sentencepiece.bpe.model";
    private const int EmbeddingDimension = 1024;
    private const int MaxSequenceLength = 512;

    // IDs spéciaux XLM-RoBERTa / BGE-M3 (convention Hugging Face / Fairseq)
    private const long ClsTokenId = 0L; // <s>
    private const long SepTokenId = 2L; // </s>
    private const long UnkTokenId = 3L; // <unk>

    private readonly InferenceSession _session;
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly bool _needsTokenTypeIds;

    private BgeM3Embedder(InferenceSession session, SentencePieceTokenizer tokenizer)
    {
        _session = session;
        _tokenizer = tokenizer;
        _needsTokenTypeIds = session.InputMetadata.ContainsKey("token_type_ids");
    }

    public static async Task<BgeM3Embedder> CreateAsync()
    {
        string modelDir = Path.Combine(FindRepoRoot(), "models", "bge-m3");
        Directory.CreateDirectory(modelDir);

        string onnxPath = Path.Combine(modelDir, "model_quantized.onnx");
        string spModelPath = Path.Combine(modelDir, "sentencepiece.bpe.model");

        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(15) };
        await EnsureFileDownloadedAsync(http, ModelUrl, onnxPath, "bge-m3 model_quantized.onnx (~542 Mo)");
        await EnsureFileDownloadedAsync(http, TokenizerUrl, spModelPath, "sentencepiece.bpe.model (~4,8 Mo)");

        await using FileStream spStream = File.OpenRead(spModelPath);
        SentencePieceTokenizer tokenizer = SentencePieceTokenizer.Create(
            spStream,
            addBeginningOfSentence: false,
            addEndOfSentence: false);

        var session = new InferenceSession(onnxPath);
        return new BgeM3Embedder(session, tokenizer);
    }

    /// <summary>
    /// Transforme un texte en vecteur dense normalisé de dimension 1024 (CLS pooling + L2, identique à BAAI/bge-m3).
    /// </summary>
    public float[] Encode(string text)
    {
        // 1. Tokenisation SentencePiece + mapping vers les IDs XLM-RoBERTa (offset +1 sur les tokens >= 3)
        //    SentencePiece brut : <unk>=0, <s>=1, </s>=2, vocab=3..249999
        //    XLM-RoBERTa / BGE-M3 : <s>=0, <pad>=1, </s>=2, <unk>=3, vocab=4..250000
        IReadOnlyList<int> spIds = _tokenizer.EncodeToIds(text);
        int contentLen = Math.Min(spIds.Count, MaxSequenceLength - 2);
        int seqLen = contentLen + 2;

        // 2. Préparation des tenseurs d'entrée [batch=1, seqLen]
        var inputIds = new DenseTensor<long>([1, seqLen]);
        var attentionMask = new DenseTensor<long>([1, seqLen]);

        inputIds[0, 0] = ClsTokenId;
        attentionMask[0, 0] = 1L;

        for (int i = 0; i < contentLen; i++)
        {
            int spId = spIds[i];
            inputIds[0, i + 1] = spId switch
            {
                0 => UnkTokenId,
                1 => ClsTokenId,
                2 => SepTokenId,
                _ => spId + 1L
            };
            attentionMask[0, i + 1] = 1L;
        }

        inputIds[0, seqLen - 1] = SepTokenId;
        attentionMask[0, seqLen - 1] = 1L;

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask)
        };

        if (_needsTokenTypeIds)
        {
            var tokenTypeIds = new DenseTensor<long>([1, seqLen]);
            inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", tokenTypeIds));
        }

        // 3. Inférence ONNX -> last_hidden_state [1, seqLen, 1024]
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
        Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> output = results[0].AsTensor<float>();

        // 4. CLS Pooling (BGE-M3 utilise le vecteur du token <s> à l'index 0)
        var embedding = new float[EmbeddingDimension];
        if (output.Dimensions.Length == 3)
        {
            for (int d = 0; d < EmbeddingDimension; d++)
            {
                embedding[d] = output[0, 0, d];
            }
        }
        else
        {
            for (int d = 0; d < EmbeddingDimension; d++)
            {
                embedding[d] = output[0, d];
            }
        }

        // 5. Normalisation L2
        float norm = TensorPrimitives.Norm(embedding);
        if (norm > 1e-12f)
        {
            TensorPrimitives.Divide(embedding, norm, embedding);
        }

        return embedding;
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
