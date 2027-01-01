// Adapted from TinyASR vad.rs and onnx.rs, Apache-2.0.
using System.Text;
using System.IO.Compression;
using System.Runtime.InteropServices;
using static System.MathF;

namespace TinyAsr;

/// <summary>Stateful Silero detector. Supply sequential, non-overlapping 512-sample frames at 16 kHz.</summary>
public sealed class SpeechDetector
{
    readonly float[] basis, ih, hh, bias, output;
    readonly float outputBias;
    readonly float[] state = new float[128], cell = new float[128], context = new float[64];
    readonly List<(float[] Kernel, float[] Bias, int Stride)> layers = [];

    public SpeechDetector(string path)
    {
        var tensors = new Dictionary<string, float[]>();
        foreach (var graph in Fields(ReadModel(path), 7)) ReadGraph(graph, 0, tensors);
        string prefix = tensors.ContainsKey("16k/stft.forward_basis_buffer") ? "16k/" : "If_0_then_branch__Inline_0__";
        float[] Get(string key, int length) => tensors.TryGetValue(prefix + key, out var a) && a.Length == length ? a : throw new InvalidDataException(key);
        basis = Get("stft.forward_basis_buffer", 258 * 256);
        int ch = 129;
        foreach (int n in new[] { 128, 64, 64, 128 })
        {
            string p = $"encoder.{layers.Count}.reparam_conv.";
            layers.Add((Get(p + "weight", n * ch * 3), Get(p + "bias", n), n == 64 ? 2 : 1));
            ch = n;
        }
        ih = Get("decoder.rnn.weight_ih", 512 * 128);
        hh = Get("decoder.rnn.weight_hh", 512 * 128);
        bias = Get("decoder.rnn.bias_ih", 512).Zip(Get("decoder.rnn.bias_hh", 512), (a, b) => a + b).ToArray();
        output = Get("decoder.decoder.2.weight", 128);
        outputBias = Get("decoder.decoder.2.bias", 1)[0];
    }
    static byte[] ReadModel(string path)
    {
        if (!path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase)) return File.ReadAllBytes(path);
        using var source = File.OpenRead(path);
        using var decompressor = new GZipStream(source, CompressionMode.Decompress);
        using var memory = new MemoryStream();
        decompressor.CopyTo(memory);
        return memory.ToArray();
    }

    static IEnumerable<ReadOnlyMemory<byte>> Fields(ReadOnlyMemory<byte> data, int field)
    {
        int p = 0;
        ulong Read()
        {
            ulong v = 0;
            for (int i = 0; i < 64 && p < data.Length; i += 7)
            {
                byte b = data.Span[p++];
                v |= (ulong)(b & 127) << i;
                if (b < 128) return v;
            }
            throw new InvalidDataException();
        }
        while (p < data.Length)
        {
            ulong tag = Read();
            int len;
            switch (tag & 7)
            {
                case 0: Read(); continue;
                case 1: len = 8; break;
                case 2: len = checked((int)Read()); break;
                case 5: len = 4; break;
                default: throw new InvalidDataException();
            }
            if (len > data.Length - p) throw new InvalidDataException();
            if ((tag >> 3) == (ulong)field && (tag & 7) == 2) yield return data.Slice(p, len);
            p += len;
        }
    }

    static void ReadGraph(ReadOnlyMemory<byte> graph, int level, Dictionary<string, float[]> dest)
    {
        if (level > 8) throw new InvalidDataException();
        static string ReadString(ReadOnlyMemory<byte> data, int field) => Encoding.UTF8.GetString(Fields(data, field).FirstOrDefault().Span);
        void Tensor(ReadOnlyMemory<byte> data, string name)
        {
            if (!name.StartsWith("16k/") && !name.StartsWith("If_0_then_branch__Inline_0__")) return;
            var raw = Fields(data, 9).FirstOrDefault();
            if (raw.IsEmpty) raw = Fields(data, 4).FirstOrDefault();
            dest[name] = MemoryMarshal.Cast<byte, float>(raw.Span).ToArray();
        }
        foreach (var tensor in Fields(graph, 5)) Tensor(tensor, ReadString(tensor, 8));
        foreach (var node in Fields(graph, 1))
            foreach (var attr in Fields(node, 5))
            {
                foreach (var nested in Fields(attr, 6)) ReadGraph(nested, level + 1, dest);
                if (ReadString(node, 4) == "Constant") foreach (var t in Fields(attr, 5)) Tensor(t, ReadString(node, 2));
            }
    }

    readonly float[] window = new float[640], first = new float[516], second = new float[516], column = new float[387];

    public void Reset() { Array.Clear(state); Array.Clear(cell); Array.Clear(context); }
    public float Probability(ReadOnlySpan<float> samples)
    {
        if (samples.Length != 512) throw new ArgumentException("Expected 512 samples.");
        var a = window;
        context.CopyTo(a, 0);
        samples.CopyTo(a.AsSpan(64));
        samples[^64..].CopyTo(context);
        for (int i = 0; i < 64; i++) a[576 + i] = a[574 - i];
        int frames = 4, ch = 129;
        var x = first;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 129; j++)
            {
                float re = Weights.Dot(a, i * 128, basis, j * 256, 256);
                float im = Weights.Dot(a, i * 128, basis, (129 + j) * 256, 256);
                x[i * 129 + j] = Sqrt(re * re + im * im);
            }
        foreach (var (w, b, stride) in layers)
        {
            int m = (frames - 1) / stride + 1;
            var col = column;
            var y = ReferenceEquals(x, first) ? second : first;
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < 3; j++)
                    for (int c = 0; c < ch; c++)
                    {
                        int r = i * stride + j - 1;
                        col[c * 3 + j] = (uint)r < frames ? x[r * ch + c] : 0;
                    }
                for (int j = 0; j < b.Length; j++) y[i * b.Length + j] = Max(0, b[j] + Weights.Dot(w, j * ch * 3, col, 0, ch * 3));
            }
            frames = m; ch = b.Length; x = y;
        }
        static float Sig(float v) => 1 / (1 + Exp(-v));
        Span<float> g = stackalloc float[512];
        for (int i = 0; i < 512; i++) g[i] = bias[i] + Weights.Dot(x, 0, ih, i * 128, 128) + Weights.Dot(state, 0, hh, i * 128, 128);
        float z = outputBias;
        for (int j = 0; j < 128; j++)
        {
            cell[j] = Sig(g[j + 128]) * cell[j] + Sig(g[j]) * Tanh(g[j + 256]);
            state[j] = Sig(g[j + 384]) * Tanh(cell[j]);
            z += Max(0, state[j]) * output[j];
        }
        return Sig(z);
    }
}
