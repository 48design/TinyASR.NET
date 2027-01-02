// Adapted from TinyASR model.rs, Apache-2.0.
using System.IO.Compression;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using TinyAsr.Int4;

namespace TinyAsr;

internal sealed partial class Weights : IDisposable
{
    internal readonly Dictionary<string, int> Config = [];
    internal readonly Dictionary<string, string> Text = [];
    internal string[] Pieces { get; private set; } = [];
    readonly Dictionary<string, float[]> values = [];
    readonly Dictionary<string, (int Rows, int Width)> shapes = [];
    readonly Dictionary<string, FloatPanels> panels = [];
    readonly Dictionary<string, Int8Projection> int8 = [];
    readonly Dictionary<string, Int4Matrix> packed = [];
    readonly Dictionary<int, Int4Workspace> buffers = [];
    internal float[] this[string name] => values[name];

    private Weights(int threads, HardwareOptions? hardware)
    {
        if (threads is < 1 or > 64) throw new ArgumentOutOfRangeException(nameof(threads));
        maxThreads = threads;
        ConfigureHardware(hardware);
    }

    internal Weights(string path, int threads = 1, HardwareOptions? hardware = null) : this(threads, hardware)
    {
        using var file = File.OpenRead(path);
        LoadTzf(file, path, hardware?.Accelerator != null);
    }

    void LoadTzf(FileStream file, string path, bool device)
    {
        try
        {
            using Stream source = path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase)
                ? new BufferedStream(new GZipStream(file, CompressionMode.Decompress, leaveOpen: true), 65536)
                : new BufferedStream(file, 65536);
            ReadTzf(source, device);
        }
        catch { Dispose(); throw; }
    }

    void ReadTzf(Stream source, bool device)
    {
        using var r = new BinaryReader(source, Encoding.UTF8, leaveOpen: true);
        long pos = 0;
        int Num() { pos += 4; return r.ReadInt32(); }
        int Byte() { pos++; return r.ReadByte(); }
        string Name() { int n = r.ReadUInt16(); pos += 2 + n; return ReadName(source, n); }
        void Align() { while (pos % 4 != 0) Byte(); }
        int Count(int max) { int n = Num(); return (uint)n <= max ? n : throw new InvalidDataException("Invalid count"); }
        int magic = Num();
        if ((magic & 0xFFFFFF) != 0x465a54 || (magic >> 24) is < '1' or > '7')
            throw new NotSupportedException("Expected TZF1 through TZF7.");
        int version = (magic >> 24) - '0';
        for (int i = Count(4096); i > 0; i--) Config.Add(Name(), Num());
        if (version >= 3)
            for (int i = Count(4096); i > 0; i--) Text.Add(Name(), Name());
        ValidateConfig();
        byte[] scratch = [];
        for (int i = Count(20000); i > 0; i--)
        {
            string key = Name();
            int type = version == 1 ? 0 : Byte(), rank = Byte(), n = rank > 0 ? Count(65536) : 1, k = 1;
            for (int j = 1; j < rank; j++) k = checked(k * Count(65536));
            if (n == 0 || k == 0 || (long)n * k > 32000000) throw new InvalidDataException();
            shapes.Add(key, (n, k));
            if (type == 0)
            {
                Align();
                float[] a = ReadFloats(source, n * k);
                pos += 4 * a.Length;
                StoreFloat(key, n, k, a);
                continue;
            }
            int bits = Byte(), g = Count(65536), half = Byte();
            if (type != 1 || bits is not (4 or 8) || g == 0 || half > 1) throw new InvalidDataException();
            int ng = (k + g - 1) / g, stride = g * ng;
            if ((long)n * stride > 64000000) throw new InvalidDataException();
            Align();
            int size = (n * stride * bits + 7) / 8;
            // INT4 is repacked before reading the next tensor. Only INT8 may
            // retain its source array in the portable fallback.
            if (bits == 4 && scratch.Length < size)
                scratch = GC.AllocateUninitializedArray<byte>((int)BitOperations.RoundUpToPowerOf2((uint)size));
            var bytes = bits == 4 ? scratch : GC.AllocateUninitializedArray<byte>(size);
            source.ReadExactly(bytes.AsSpan(0, size));
            pos += size;
            Align();
            float[] scales = ReadFloats(source, n * ng, half == 1);
            pos += (half == 1 ? 2 : 4) * scales.Length;
            sbyte Code(int j) => bits == 8 ? (sbyte)bytes[j] : (sbyte)(((bytes[j / 2] >> (4 * (j % 2))) & 15) - 8);
            if (bits == 8 && k == g && n > 0 && k % 16 == 0 && k <= 4096 && n % 16 == 0 && (key.StartsWith("encoder_embed.conv") || key.StartsWith("decoder.lstm") || key == "joiner.encoder_proj.weight" || key == "joiner.decoder_proj.weight"))
            {
                int8.Add(key, new(bytes, scales, k, key is "encoder_embed.conv.7.weight" or "encoder_embed.conv.4.weight"));
                continue;
            }
            if (rank == 2 && bits == 4 && g == 64 && k == stride && !key.EndsWith(".proj.weight") && !key.EndsWith(".rel_pos.weight") && (key.StartsWith("encoder.") || key.StartsWith("eou_head.")) && key.EndsWith(".weight"))
            {
                packed.Add(key, Int4Matrix.FromTzf(n, k, bytes.AsSpan(0, size), scales));
                if (device)
                {
                    var codes = new sbyte[k * n];
                    for (int j = 0; j < codes.Length; j++) codes[j] = Code(j);
                    RegisterDevice(packed[key], n, k, g, codes, scales);
                }
                if (!buffers.ContainsKey(k)) buffers.Add(k, new(k, g));
            }
            else
            {
                float[] a = new float[n * k];
                for (int j = 0; j < n; j++)
                    for (int c = 0; c < k; c++)
                        a[j * k + c] = Code(j * stride + c) * scales[j * ng + c / g];
                StoreFloat(key, n, k, a);
            }
        }
        Pieces = new string[Count(65536)];
        for (int i = 0; i < Pieces.Length; i++) Pieces[i] = Name();
        ConfigureLanguages();
    }

    static string ReadName(Stream source, int length)
    {
        Span<byte> data = length <= 256 ? stackalloc byte[length] : new byte[length];
        source.ReadExactly(data);
        return Encoding.UTF8.GetString(data);
    }

    static float[] ReadFloats(Stream source, int count, bool half = false)
    {
        float[] result = GC.AllocateUninitializedArray<float>(count);
        if (!half)
        {
            source.ReadExactly(MemoryMarshal.AsBytes(result.AsSpan()));
            if (!BitConverter.IsLittleEndian)
                ReverseFloats(result);
            return result;
        }

        // Load half values into the upper half of the same allocation. Forward
        // expansion can only overwrite a value after it has already been read.
        Span<Half> values = MemoryMarshal.Cast<float, Half>(result.AsSpan())[count..];
        source.ReadExactly(MemoryMarshal.AsBytes(values));
        if (!BitConverter.IsLittleEndian)
            foreach (ref var word in MemoryMarshal.Cast<Half, ushort>(values))
                word = System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(word);
        for (int i = 0; i < count; i++) result[i] = (float)values[i];
        return result;

        static void ReverseFloats(Span<float> values)
        {
            foreach (ref var word in MemoryMarshal.Cast<float, uint>(values))
                word = System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(word);
        }
    }

    private void ValidateConfig()
    {
        if (Chunk is not (16 or 32) || Left is < 0 or > 1024 || Left % Chunk != 0 ||
            Config["context"] is < 1 or > 16 || Config.GetValueOrDefault("dec_conv2_k") is < 0 or > 16 ||
            Config.GetValueOrDefault("dec_conv2_k") > Config["context"])
            throw new NotSupportedException("Unsupported chunk or decoder context.");
        if (!IsZap)
        {
            int[] dimensions = [192, 256, 384, 512, 384, 256];
            if (Config["n_stacks"] != 6 || Config["decoder_dim"] != 512 || Config["joiner_dim"] != 512 ||
                Config["pos_dim"] != 48 || Config["context"] != 2)
                throw new NotSupportedException("Unsupported Zipformer dimensions.");
            for (int stack = 0; stack < 6; stack++)
                if (Config["encoder_dim." + stack] != dimensions[stack] || Config["query_head_dim." + stack] != 32 ||
                    Config["pos_head_dim." + stack] != 4 || Config["value_head_dim." + stack] != 12)
                    throw new NotSupportedException("Unsupported Zipformer stack.");
        }
    }

    void StoreFloat(string key, int n, int k, float[] data)
    {
        if (!IsZap)
        {
            if (key == "encoder_embed.out.weight") TransposeBlocks(19);
            else if (key is "encoder_embed.conv.4.weight" or "encoder_embed.conv.7.weight") TransposeBlocks(9);
            else if (key.EndsWith(".chunkwise_conv_scale"))
                TransposeBlocks(k / Config["encoder_dim." + key.Split('.')[2]]);
            else if (key.EndsWith("_conv.weight") && key.Contains("depthwise_conv"))
            {
                var transposed = new float[data.Length];
                for (int j = 0; j < n; j++)
                    for (int c = 0; c < k; c++) transposed[c * n + j] = data[j * k + c];
                data = transposed;
            }
        }
        bool front = IsZap && key.EndsWith(".weight") &&
            (key.StartsWith("encoder_embed.conv.") || key.StartsWith("encoder_embed.convnext.pointwise_conv"));
        if (FloatPanels.IsSupported && n % 16 == 0 &&
            (front || key.EndsWith(".out_proj.weight") || key.EndsWith(".linear_pos.weight") ||
            key is "encoder_embed.out.weight" or "joiner.output_linear.weight" or "encoder_embed.conv.4.weight"))
            panels.Add(key, new(data, n, k));
        else values.Add(key, data);

        void TransposeBlocks(int taps)
        {
            if (taps <= 0 || k % taps != 0) throw new InvalidDataException(key);
            var result = new float[data.Length];
            for (int i = 0; i < data.Length; i++)
                result[i / k * k + i % taps * (k / taps) + i % k / taps] = data[i];
            data = result;
        }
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
        Multiply(layer, x, y, language);
        return y;
    }

    void Multiply(Projection layer, Tensor x, Tensor y, int language)
    {
        int m = x.Length / layer.K;
        var bias = layer.Bias;
        if (layer.Int8 is { } quantized) quantized.Run(x.Span, y.Span, bias);
        else if (layer.Int4 is { } matrix)
        {
            if (devices != null && TryDevice(layer, x, y, m)) return;
            if (SplitRows(m, layer.N, layer.K)) MultiplyRows(layer, x.Data, y.Data, m);
            else matrix.Multiply(x.Span, bias, y.Span, buffers[layer.K]);
        }
        else if (layer.Float is { } fp) fp.Run(x.Span, y.Span, bias, ExclusiveBlocks ? language : -1);
        else if (SplitRows(m, layer.N, layer.K)) MultiplyRows(layer, x.Data, y.Data, m);
        else FloatRows(layer, x.Data, y.Data, 0, m);
    }

    public void Dispose()
    {
        DisposeDevice();
        attention = [];
        beamWorkspace = null;
        inputGates.Clear();
        foreach (var team in workers.Values) foreach (var scratch in team) scratch.Dispose();
        workers.Clear();
        embedding.Clear();
        streaming.Clear();
        offline.Clear();
        foreach (var m in packed.Values) m.Dispose();
        foreach (var b in buffers.Values) b.Dispose();
    }
}
