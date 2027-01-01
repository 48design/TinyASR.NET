// Adapted from TinyASR model.rs, Apache-2.0.
using System.IO.Compression;
using System.Numerics;
using System.Text;
using TinyAsr.Int4;

namespace TinyAsr;

internal sealed partial class Weights : IDisposable
{
    internal readonly Dictionary<string, int> Config = [];
    internal readonly Dictionary<string, string> Text = [];
    internal readonly string[] Pieces;
    readonly Dictionary<string, float[]> values = [];
    readonly Dictionary<string, (int Rows, int Width)> shapes = [];
    readonly Dictionary<string, FloatPanels> panels = [];
    readonly Dictionary<string, Int8Projection> int8 = [];
    readonly Dictionary<string, Int4Matrix> packed = [];
    readonly Dictionary<int, Int4Workspace> buffers = [];
    internal float[] this[string name] => values[name];

    internal Weights(string path)
    {
        using var file = File.OpenRead(path);
        using Stream source = path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase) ? new GZipStream(file, CompressionMode.Decompress) : file;
        using var r = new BinaryReader(source);
        long pos = 0;
        int Num() { pos += 4; return r.ReadInt32(); }
        int Byte() { pos++; return r.ReadByte(); }
        string Name() { int n = r.ReadUInt16(); pos += 2 + n; return Encoding.UTF8.GetString(r.ReadBytes(n)); }
        void Align() { while (pos % 4 != 0) Byte(); }
        int Count(int max) { int n = Num(); return (uint)n <= max ? n : throw new InvalidDataException("Invalid count"); }
        if (Num() != 0x35465a54) throw new NotSupportedException("Expected TZF5");
        for (int i = Count(4096); i > 0; i--) Config.Add(Name(), Num());
        for (int i = Count(4096); i > 0; i--) Text.Add(Name(), Name());
        if (Text.GetValueOrDefault("lang.0") != "fr" || Text.GetValueOrDefault("lang.1") != "de" ||
            Config["lang_size"] != 1024 || Config["shared"] != 32 || Config["n_stacks"] != 6 || Config["chunk"] != 32 || Config["decoder_dim"] != 512)
            throw new NotSupportedException("Expected the fr-de Zipformer architecture");
        for (int i = Count(20000); i > 0; i--)
        {
            string key = Name();
            int type = Byte(), rank = Byte(), n = rank > 0 ? Count(65536) : 1, k = 1;
            for (int j = 1; j < rank; j++) k = checked(k * Count(65536));
            if (n == 0 || k == 0 || (long)n * k > 32000000) throw new InvalidDataException();
            shapes.Add(key, (n, k));
            if (type == 0)
            {
                Align();
                float[] a = new float[n * k];
                for (int j = 0; j < a.Length; j++) a[j] = BitConverter.Int32BitsToSingle(Num());
                values.Add(key, a);
                continue;
            }
            int bits = Byte(), g = Count(65536), half = Byte();
            if (type != 1 || bits is not (4 or 8) || g == 0 || half > 1) throw new InvalidDataException();
            int ng = (k + g - 1) / g, stride = g * ng;
            if ((long)n * stride > 64000000) throw new InvalidDataException();
            Align();
            int size = (n * stride * bits + 7) / 8;
            var bytes = r.ReadBytes(size); pos += size;
            if (bytes.Length != size) throw new EndOfStreamException();
            Align();
            float[] scales = new float[n * ng];
            for (int j = 0; j < scales.Length; j++)
            {
                scales[j] = half == 1 ? (float)r.ReadHalf() : r.ReadSingle();
                pos += half == 1 ? 2 : 4;
            }
            sbyte Code(int j) => bits == 8 ? (sbyte)bytes[j] : (sbyte)(((bytes[j / 2] >> (4 * (j % 2))) & 15) - 8);
            if (bits == 8 && k == g && n > 0 && k % 16 == 0 && k <= 4096 && n % 16 == 0 && (key.StartsWith("encoder_embed.conv") || key.StartsWith("decoder.lstm") || key == "joiner.encoder_proj.weight" || key == "joiner.decoder_proj.weight"))
            {
                int8.Add(key, new(bytes, scales, k, key is "encoder_embed.conv.7.weight" or "encoder_embed.conv.4.weight"));
                continue;
            }
            if (rank == 2 && bits == 4 && g == 64 && k == stride && key.StartsWith("encoder.") && key.EndsWith(".weight"))
            {
                var codes = new sbyte[k * n];
                for (int j = 0; j < codes.Length; j++) codes[j] = Code(j);
                packed.Add(key, new(n, k, g, codes, scales));
                if (!buffers.ContainsKey(k)) buffers.Add(k, new(k, g));
            }
            else
            {
                float[] a = new float[n * k];
                for (int j = 0; j < n; j++)
                    for (int c = 0; c < k; c++) a[j * k + (key switch
                        {
                            "encoder_embed.out.weight" => c % 19 * 128 + c / 19,
                            "encoder_embed.conv.4.weight" or "encoder_embed.conv.7.weight" => c % 9 * (k / 9) + c / 9,
                            _ => c
                        })] = Code(j * stride + c) * scales[j * ng + c / g];
                if (key.EndsWith(".chunkwise_conv_scale"))
                {
                    int channels = Config["encoder_dim." + key.Split('.')[2]], taps = k / channels;
                    float[] scalesByTap = new float[a.Length];
                    for (int j = 0; j < a.Length; j++) scalesByTap[j / k * k + j % taps * channels + j % k / taps] = a[j];
                    a = scalesByTap;
                }
                if (key.EndsWith("_conv.weight") && key.Contains("depthwise_conv"))
                {
                    float[] transposed = new float[a.Length];
                    for (int j = 0; j < n; j++)
                        for (int c = 0; c < k; c++) transposed[c * n + j] = a[j * k + c];
                    a = transposed;
                }
                if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported && n % 16 == 0 &&
                    (key.EndsWith(".out_proj.weight") || key.EndsWith(".linear_pos.weight") ||
                    key is "encoder_embed.out.weight" or "joiner.output_linear.weight" or "encoder_embed.conv.4.weight"))
                    panels.Add(key, new(a, n, k));
                else values.Add(key, a);
            }
        }
        Pieces = new string[Count(65536)];
        for (int i = 0; i < Pieces.Length; i++) Pieces[i] = Name();
    }

    internal static float Dot(float[] x, int a, float[] w, int b, int k)
    {
        int i = 0, v = Vector<float>.Count;
        var sum = Vector<float>.Zero;
        for (; i <= k - v; i += v) sum += new Vector<float>(x, a + i) * new Vector<float>(w, b + i);
        float s = Vector.Sum(sum);
        for (; i < k; i++) s += x[a + i] * w[b + i];
        return s;
    }

    readonly record struct Projection(int N, int K, float[]? Bias, Int8Projection? Int8, Int4Matrix? Int4, FloatPanels? Float, float[]? Original);
    readonly Dictionary<string, Projection> layers = new(StringComparer.Ordinal);

    Projection Resolve(string name)
    {
        string key = name.StartsWith("decoder.lstm.weight", StringComparison.Ordinal) ? name : name + ".weight";
        var (n, k) = shapes[key];
        values.TryGetValue(name + ".bias", out var bias);
        int8.TryGetValue(key, out var quantized);
        packed.TryGetValue(key, out var matrix);
        panels.TryGetValue(key, out var fp);
        values.TryGetValue(key, out var original);
        return layers[name] = new(n, k, bias, quantized, matrix, fp, original);
    }

    internal float[] Linear(string name, float[] x, int language = -1)
    {
        if (!layers.TryGetValue(name, out var layer)) layer = Resolve(name);
        int n = layer.N, k = layer.K;
        if (x.Length % k != 0) throw new InvalidDataException(name);
        int m = x.Length / k;
        float[] y = Rent(checked(m * n));
        var bias = layer.Bias;
        if (layer.Int8 is { } quantized) quantized.Run(x, y, bias);
        else if (layer.Int4 is { } matrix) matrix.Multiply(x, bias, y, buffers[k]);
        else if (layer.Float is { } fp) fp.Run(x, y, bias, language);
        else
        {
            var w = layer.Original!;
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++) y[i * n + j] = Dot(x, i * k, w, j * k, k) + (bias?[j] ?? 0);
        }
        return y;
    }

    public void Dispose()
    {
        attention = [];
        inputGates.Clear();
        streaming.Clear();
        offline.Clear();
        foreach (var m in packed.Values) m.Dispose();
        foreach (var b in buffers.Values) b.Dispose();
    }
}
