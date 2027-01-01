// Adapted from dkaraush/tinyasr tinypar.rs, Apache-2.0.
using System.IO.Compression;
using System.Numerics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using static System.MathF;

namespace TinyAsr;

public readonly record struct BreakProbabilities(float Space, float Line, float Paragraph);

public sealed partial class ParagraphModel
{
    readonly Dictionary<string, float[]> tensors = [];
    readonly Dictionary<string, FloatPanels> matrices = [];
    readonly string[] languages;
    readonly float lineThreshold, paragraphThreshold;

    public ParagraphModel(string modelPath)
    {
        using var file = File.OpenRead(modelPath);
        using Stream stream = modelPath.EndsWith(".gz", StringComparison.OrdinalIgnoreCase)
            ? new GZipStream(file, CompressionMode.Decompress) : file;
        using var r = new BinaryReader(stream);
        if (!r.ReadBytes(8).AsSpan().SequenceEqual("TPAR4\0\0\0"u8)) throw new InvalidDataException("Expected TPAR4.");
        int length = r.ReadInt32();
        if (length is <= 0 or > 1048576) throw new InvalidDataException("Invalid TPAR4 header length.");
        using var header = JsonDocument.Parse(r.ReadBytes(length));
        var meta = header.RootElement.GetProperty("meta");
        languages = meta.GetProperty("lang_list").EnumerateArray().Select(e => e.GetString()!).ToArray();
        if (languages.Length is < 1 or > 512) throw new InvalidDataException("Invalid language count.");
        float Threshold(string name, float fallback) =>
            meta.TryGetProperty(name, out var item) ? Math.Clamp(item.GetSingle(), .05f, .95f) : fallback;
        lineThreshold = Threshold("tau_nl", .45f);
        paragraphThreshold = Max(.5f, Threshold("tau_pp", .34f));
        int budget = 2_000_000;
        float ReadValue()
        {
            float value = (float)r.ReadHalf();
            return float.IsFinite(value) ? value : throw new InvalidDataException("Nonfinite TPAR4 weight.");
        }
        foreach (var spec in header.RootElement.GetProperty("tensors").EnumerateArray())
        {
            string key = spec.GetProperty("name").GetString()!;
            int size = 1;
            foreach (var d in spec.GetProperty("shape").EnumerateArray())
            {
                if (d.GetInt32() <= 0) throw new InvalidDataException(key);
                size = checked(size * d.GetInt32());
            }
            if ((budget -= size) < 0) throw new InvalidDataException("Oversized TPAR4 model.");
            var values = new float[size];
            if (spec.GetProperty("dtype").GetString() == "q4g64")
            {
                int count = spec.GetProperty("n_packed").GetInt32();
                int groups = (size + 63) / 64;
                if (count != groups * 32 || spec.GetProperty("n_scales").GetInt32() != groups * 2)
                    throw new InvalidDataException(key);
                var packed = r.ReadBytes(count);
                if (packed.Length != count) throw new EndOfStreamException();
                float scale = 0;
                for (int i = 0; i < size; i++)
                {
                    if (i % 64 == 0) scale = ReadValue();
                    values[i] = (((packed[i / 2] >> ((i % 2) * 4)) & 15) - 8) * scale;
                }
            }
            else
            {
                if (spec.GetProperty("dtype").GetString() != "f16" || spec.GetProperty("n_bytes").GetInt32() != size * 2)
                    throw new InvalidDataException(key);
                for (int i = 0; i < size; i++) values[i] = ReadValue();
            }
            tensors.Add(key, values);
        }

        void Check(string name, int rows, int cols = 1)
        {
            if (!tensors.TryGetValue(name, out var t) || t.Length != rows * cols) throw new InvalidDataException(name);
            if (Avx512F.IsSupported && rows % 16 == 0 && cols > 1)
                matrices.Add(name, new FloatPanels(t, rows, cols));
        }
        void Layer(string p, int rows, int cols = 1)
        {
            Check(p + "weight", rows, cols);
            Check(p + "bias", rows);
        }
        Check("emb.weight", 8192 * 64);
        Check("lang_emb.weight", languages.Length * 16);
        Check("pos_emb.weight", 64 * 160);
        Layer("in_proj.0.", 160, 223);
        Layer("in_proj.1.", 160);
        for (int i = 0; i < 4; i++)
        {
            string p = $"encoder.layers.{i}.";
            Layer(p + "self_attn.in_proj_", 480, 160);
            Layer(p + "self_attn.out_proj.", 160, 160);
            Layer(p + "linear1.", 320, 160);
            Layer(p + "linear2.", 160, 320);
            Layer(p + "norm1.", 160);
            Layer(p + "norm2.", 160);
        }
        Layer("head.0.", 320);
        Layer("head.1.", 160, 320);
        Layer("head.3.", 3, 160);
    }

    void Linear(string p, float[] x, float[] output)
    {
        var b = tensors[p + "bias"];
        if (matrices.TryGetValue(p + "weight", out var matrix))
        {
            matrix.Run(x, output, b, -1);
            return;
        }
        var weights = tensors[p + "weight"];
        int k = weights.Length / b.Length;
        for (int row = 0; row < x.Length / k; row++)
            for (int j = 0; j < b.Length; j++)
            {
                int i = 0;
                var partial = Vector<float>.Zero;
                for (; i <= k - Vector<float>.Count; i += Vector<float>.Count)
                    partial += new Vector<float>(weights, j * k + i) * new Vector<float>(x, row * k + i);
                float sum = b[j] + Vector.Sum(partial);
                for (; i < k; i++) sum += weights[j * k + i] * x[row * k + i];
                output[row * b.Length + j] = sum;
            }
    }

    void Norm(string p, float[] x, float[] output)
    {
        var w = tensors[p + "weight"];
        var b = tensors[p + "bias"];
        for (int i = 0; i < x.Length; i += b.Length)
        {
            float mean = 0, variance = 0;
            for (int j = 0; j < b.Length; j++) mean += x[i + j];
            mean *= 1f / b.Length;
            for (int j = 0; j < b.Length; j++) { float t = x[i + j] - mean; variance += t * t; }
            float inv = 1 / Sqrt(variance * (1f / b.Length) + 1e-5f);
            for (int j = 0; j < b.Length; j++) output[i + j] = (x[i + j] - mean) * inv * w[j] + b[j];
        }
    }

    static float Gelu(float x) => .5f * x * (1 + Tanh(.7978845608f * (x + .044715f * x * x * x)));

    static void Softmax(Span<float> a)
    {
        float max = float.NegativeInfinity, sum = 0;
        foreach (float v in a) max = Max(max, v);
        foreach (ref float v in a) sum += v = Exp(v - max);
        foreach (ref float v in a) v *= 1 / sum;
    }

    static void Attention(float[] qkv, float[] output, int n)
    {
        Span<float> scores = stackalloc float[n];
        Array.Clear(output);
        for (int head = 0; head < 160; head += 40)
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    float dot = 0;
                    for (int d = 0; d < 40; d++)
                        dot += qkv[i * 480 + head + d] * qkv[j * 480 + 160 + head + d];
                    scores[j] = dot * (1 / Sqrt(40));
                }
                Softmax(scores);
                for (int j = 0; j < n; j++)
                    for (int d = 0; d < 40; d++)
                        output[i * 160 + head + d] += scores[j] * qkv[j * 480 + 320 + head + d];
            }
    }

    public BreakProbabilities[] Predict(ReadOnlySpan<string> sentences, string language = "de",
        ReadOnlySpan<float?> pauses = default)
    {
        int n = sentences.Length;
        if (n == 0) return [];
        if (n > 64) throw new ArgumentOutOfRangeException(nameof(sentences));
        var features = Features(sentences, language, pauses);
        var h = new float[n * 160];
        var norm = new float[n * 160];
        var att = new float[n * 160];
        var qkv = new float[n * 480];
        var mid = new float[n * 320];
        Linear("in_proj.0.", features, h);
        Norm("in_proj.1.", h, h);
        var position = tensors["pos_emb.weight"];
        for (int i = 0; i < h.Length; i++) h[i] = Gelu(h[i]) + position[i];
        for (int layer = 0; layer < 4; layer++)
        {
            string p = $"encoder.layers.{layer}.";
            Norm(p + "norm1.", h, norm);
            Linear(p + "self_attn.in_proj_", norm, qkv);
            Attention(qkv, att, n);
            Linear(p + "self_attn.out_proj.", att, norm);
            for (int i = 0; i < h.Length; i++) h[i] += norm[i];
            Norm(p + "norm2.", h, norm);
            Linear(p + "linear1.", norm, mid);
            for (int i = 0; i < mid.Length; i++) mid[i] = Gelu(mid[i]);
            Linear(p + "linear2.", mid, norm);
            for (int i = 0; i < h.Length; i++) h[i] += norm[i];
        }
        for (int i = 0; i < n; i++)
        {
            Array.Copy(h, Math.Max(0, i - 1) * 160, mid, i * 320, 160);
            Array.Copy(h, i * 160, mid, i * 320 + 160, 160);
        }
        Norm("head.0.", mid, mid);
        Linear("head.1.", mid, h);
        for (int i = 0; i < h.Length; i++) h[i] = Gelu(h[i]);
        var logits = new float[3 * n];
        Linear("head.3.", h, logits);
        var result = new BreakProbabilities[n];
        for (int i = 0; i < n; i++)
        {
            var a = logits.AsSpan(i * 3, 3);
            Softmax(a);
            result[i] = new(a[0], a[1], a[2]);
        }
        return result;
    }
}
