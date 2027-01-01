// Adapted from dkaraush/tinyasr src/lid/mod.rs, Apache-2.0.
using System.IO.Compression;
using System.Numerics;
using System.Runtime.Intrinsics.X86;
using System.Text;
using TinyAsr.Int4;
using static System.MathF;

namespace TinyAsr;

public enum LanguageMode { Fast, Exact }
public readonly record struct LanguagePrediction(string Code, float Probability);

public sealed partial class LanguageIdentifier : IDisposable
{
    const int MaxSamples = 30 * 16000;
    readonly int mels, d, heads;
    readonly string[] codes;
    readonly int[][] sisters;
    readonly float[] filters, position, pool;
    readonly float poolBias;
    readonly Projection conv1, conv2, classifier;
    readonly Layer[] layers;
    readonly Normalization outputNorm, poolNorm;
    readonly List<Int4Matrix> matrices = [];
    bool disposed;
    public IReadOnlyList<string> Languages { get; }

    sealed record Layer(Normalization First, Projection Q, Projection K, Projection V, Projection Output,
        Normalization Second, Projection Expand, Projection Reduce);

    sealed class Normalization(float[] weights, float[] bias)
    {
        internal void Apply(float[] x)
        {
            int width = weights.Length;
            for (int i = 0; i < x.Length; i += width)
            {
                float mean = 0, variance = 0;
                for (int j = 0; j < width; j++) mean += x[i + j];
                mean *= 1f / width;
                for (int j = 0; j < width; j++) { float t = x[i + j] - mean; variance += t * t; }
                float inverse = 1 / Sqrt(variance * (1f / width) + 1e-5f);
                for (int j = 0; j < width; j++) x[i + j] = (x[i + j] - mean) * inverse * weights[j] + bias[j];
            }
        }
    }

    sealed class Projection(int n, int k, float[]? w, Int4Matrix? packed, int group, float[]? bias)
    {
        readonly FloatPanels? panels = w != null && n % 16 == 0 && Avx512F.IsSupported ? new(w, n, k) : null;

        internal float[] Apply(float[] x)
        {
            int rows = x.Length / k;
            var y = new float[rows * n];
            if (packed is not null)
            {
                using var scratch = new Int4Workspace(k, group);
                packed.Multiply(x, bias, y, scratch);
            }
            else if (panels is not null) panels.Run(x, y, bias, -1);
            else
                for (int i = 0; i < rows; i++)
                    for (int j = 0; j < n; j++) y[i * n + j] = Dot(x, i * k, w!, j * k, k) + (bias?[j] ?? 0);
            return y;
        }
    }

    public LanguageIdentifier(string modelPath)
    {
        using var file = File.OpenRead(modelPath);
        using Stream source = modelPath.EndsWith(".gz", StringComparison.OrdinalIgnoreCase)
            ? new GZipStream(file, CompressionMode.Decompress) : file;
        using var reader = new BinaryReader(source);
        int Count(int max)
        {
            int n = reader.ReadInt32();
            return n > 0 && n <= max ? n : throw new InvalidDataException("Invalid TinyLID dimension.");
        }
        if (!reader.ReadBytes(4).AsSpan().SequenceEqual("TLID"u8) || reader.ReadInt32() != 1)
            throw new InvalidDataException("Expected TinyLID v1.");
        mels = Count(1024);
        d = Count(2048);
        heads = Count(d);
        if (d < 4 || d % heads != 0 || d % 2 != 0) throw new InvalidDataException("Invalid TinyLID dimensions.");
        int[] widths = new int[Count(64)];
        codes = new string[Count(4096)];
        Languages = Array.AsReadOnly(codes);
        for (int i = 0; i < widths.Length; i++) widths[i] = Count(16384);
        var names = new string[codes.Length][];
        for (int i = 0; i < codes.Length; i++)
        {
            string[] entry = Encoding.UTF8.GetString(reader.ReadBytes(reader.ReadByte())).Split('\0', 2);
            codes[i] = Rename(entry[0]);
            names[i] = entry.Length == 1 ? [] : entry[1].Split(',', StringSplitOptions.RemoveEmptyEntries).Select(Rename).ToArray();
        }
        sisters = RelatedLanguages(names);
        int budget = 32_000_000;
        float[] Floats(int n)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = reader.ReadSingle();
            return a;
        }
        float[]? Read(int rows, int cols, bool keepPacked, float factor, out Int4Matrix? matrix, out int group)
        {
            matrix = null;
            group = 0;
            int kind = reader.ReadByte();
            int size = checked(rows * cols);
            if (reader.ReadInt32() != rows || reader.ReadInt32() != cols || (budget -= size) < 0)
                throw new InvalidDataException("Invalid TinyLID tensor.");
            if (kind == 0)
            {
                var data = Floats(size);
                if (factor != 1) for (int i = 0; i < size; i++) data[i] *= factor;
                return data;
            }
            if (kind != 1) throw new InvalidDataException("Unknown TinyLID tensor format.");
            group = Count(size);
            if (size % group != 0 || size % 2 != 0) throw new InvalidDataException("Invalid TinyLID quantization.");
            var scales = new float[size / group];
            for (int i = 0; i < scales.Length; i++) scales[i] = (float)reader.ReadHalf() * factor;
            byte[] packed = reader.ReadBytes(size / 2);
            if (packed.Length != size / 2) throw new EndOfStreamException();
            var values = new sbyte[size];
            for (int i = 0; i < size; i++) values[i] = (sbyte)(((packed[i / 2] >> (4 * (i % 2))) & 15) - 8);
            if (keepPacked && cols % group == 0 && group % 16 == 0)
            {
                matrices.Add(matrix = new(rows, cols, group, values, scales));
                return null;
            }
            var w = new float[size];
            for (int i = 0; i < size; i++) w[i] = values[i] * scales[i / group];
            return w;
        }
        float[] Vec(int n, float factor = 1) => Read(n, 1, false, factor, out _, out _)!;
        Normalization Norm() => new(Vec(d), Vec(d));
        Projection Linear(int rows, int cols, bool bias = true, float factor = 1)
        {
            var data = Read(rows, cols, true, factor, out var matrix, out int group);
            return new(rows, cols, data, matrix, group, bias ? Vec(rows, factor) : null);
        }
        try
        {
            filters = Floats(mels * 201);
            conv1 = Linear(d, 3 * mels);
            conv2 = Linear(d, 3 * d);
            layers = new Layer[widths.Length];
            for (int i = 0; i < layers.Length; i++)
                layers[i] = new(Norm(), Linear(d, d, factor: 1 / Sqrt(d / heads)), Linear(d, d, false), Linear(d, d),
                    Linear(d, d), Norm(), Linear(widths[i], d), Linear(d, widths[i]));
            outputNorm = Norm();
            pool = Read(1, d, false, 1, out _, out _)!;
            poolBias = Vec(1)[0];
            poolNorm = Norm();
            classifier = Linear(codes.Length, d);
            if (source.ReadByte() != -1) throw new InvalidDataException("Trailing data in TinyLID model.");
        }
        catch { Dispose(); throw; }
        position = new float[1500 * d];
        for (int i = 0; i < d / 2; i++)
        {
            double period = Math.Exp(-Math.Log(10000) * i / (d / 2 - 1));
            for (int t = 0; t < 1500; t++)
            {
                var (sin, cos) = Math.SinCos(t * period);
                position[t * d + i] = (float)sin;
                position[t * d + i + d / 2] = (float)cos;
            }
        }
    }

    public void Dispose()
    {
        disposed = true;
        foreach (var matrix in matrices) matrix.Dispose();
    }

    static float Dot(float[] x, int a, float[] y, int b, int n)
    {
        var sum = Vector<float>.Zero;
        int j = 0;
        for (; j <= n - Vector<float>.Count; j += Vector<float>.Count)
            sum += new Vector<float>(x, a + j) * new Vector<float>(y, b + j);
        float s = Vector.Sum(sum);
        for (; j < n; j++) s += x[a + j] * y[b + j];
        return s;
    }

    static float FastExp(float value)
    {
        float t = Math.Clamp(value * 1.44269504f, -126, 126);
        int i = (int)Floor(t);
        float f = t - i;
        float p = 1 + f * (.6931472f + f * (.2402265f + f * (.05550411f + f * (.009618129f + f * .001333355f))));
        return BitConverter.Int32BitsToSingle((i + 127) << 23) * p;
    }

    static void Gelu(float[] x)
    {
        foreach (ref float v in x.AsSpan())
        {
            float z = v * .70710678f;
            float t = 1 / (1 + .3275911f * Abs(z));
            float poly = t * (.2548296f + t * (-.28449674f + t * (1.4214137f + t * (-1.453152f + t * 1.0614054f))));
            float erf = 1 - poly * FastExp(-z * z);
            v = .5f * v * (1 + (z < 0 ? -erf : erf));
        }
    }

    static void Softmax(Span<float> x)
    {
        float maximum = float.NegativeInfinity, sum = 0;
        foreach (float v in x) maximum = Max(maximum, v);
        Span<float> sums = stackalloc float[8];
        sums.Clear();
        for (int i = 0; i < x.Length; i++) sums[i & 7] += x[i] = FastExp(x[i] - maximum);
        foreach (float s in sums) sum += s;
        foreach (ref float v in x) v *= 1 / sum;
    }

    static float[] Convolve(float[] x, int width, int stride, Projection projection)
    {
        int count = x.Length / width / stride;
        var col = new float[count * width * 3];
        for (int i = 0; i < count; i++)
            for (int j = 0; j < 3; j++)
            {
                int row = i * stride + j - 1;
                if ((uint)row >= x.Length / width) continue;
                for (int k = 0; k < width; k++) col[(i * width + k) * 3 + j] = x[row * width + k];
            }
        var result = projection.Apply(col);
        Gelu(result);
        return result;
    }

    float[] Attention(float[] query, float[] key, float[] value, int rows)
    {
        int count = key.Length / d, size = d / heads;
        var result = new float[rows * d];
        if (Avx512F.IsSupported && size % 16 == 0)
        {
            int stride = (count + 15) & ~15;
            var queries = new float[rows * size];
            var keys = new float[stride * size];
            var values = new float[size * stride];
            var attention = new float[rows * stride];
            var output = new float[rows * size];
            for (int head = 0; head < d; head += size)
            {
                for (int i = 0; i < rows; i++) Array.Copy(query, i * d + head, queries, i * size, size);
                for (int i = 0; i < count; i++)
                {
                    Array.Copy(key, i * d + head, keys, i * size, size);
                    for (int j = 0; j < size; j++) values[j * stride + i] = value[i * d + head + j];
                }
                new FloatPanels(keys, stride, size).Run(queries, attention, null, -1);
                for (int i = 0; i < rows; i++) Softmax(attention.AsSpan(i * stride, count));
                new FloatPanels(values, size, stride).Run(attention, output, null, -1);
                for (int i = 0; i < rows; i++) Array.Copy(output, i * size, result, i * d + head, size);
            }
            return result;
        }
        var scores = new float[count];
        for (int h = 0; h < d; h += size)
            for (int i = 0; i < rows; i++)
            {
                int dst = i * d + h;
                for (int j = 0; j < count; j++) scores[j] = Dot(query, dst, key, j * d + h, size);
                Softmax(scores);
                for (int j = 0; j < count; j++)
                {
                    int src = j * d + h, a = 0;
                    for (; a <= size - Vector<float>.Count; a += Vector<float>.Count)
                        (new Vector<float>(result, dst + a) + scores[j] * new Vector<float>(value, src + a)).CopyTo(result, dst + a);
                    for (; a < size; a++) result[dst + a] += scores[j] * value[src + a];
                }
            }
        return result;
    }

    public float[] Predict(ReadOnlySpan<float> pcm, LanguageMode mode = LanguageMode.Fast)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        int length = Math.Min(MaxSamples, pcm.Length);
        int frames = mode == LanguageMode.Exact ? 1500 : Math.Max(1, (length + 319) / 320);
        int valid = Math.Max(1, length / 320);
        var padded = new float[frames * 320];
        pcm[..length].CopyTo(padded);
        var x = Convolve(Convolve(LogMel(padded), mels, 1, conv1), d, 2, conv2);
        for (int i = 0; i < x.Length; i++) x[i] += position[i];
        foreach (var layer in layers)
        {
            int rows = layer == layers[^1] ? valid : frames;
            var h = x.ToArray();
            layer.First.Apply(h);
            var y = layer.Output.Apply(Attention(layer.Q.Apply(h), layer.K.Apply(h), layer.V.Apply(h), rows));
            for (int i = 0; i < y.Length; i++) y[i] += x[i];
            var normalized = y.ToArray();
            layer.Second.Apply(normalized);
            var mid = layer.Expand.Apply(normalized);
            Gelu(mid);
            x = layer.Reduce.Apply(mid);
            for (int i = 0; i < x.Length; i++) x[i] += y[i];
        }
        outputNorm.Apply(x);
        var scores = new float[valid];
        for (int i = 0; i < valid; i++) scores[i] = Dot(x, i * d, pool, 0, d) + poolBias;
        Softmax(scores);
        var pooled = new float[d];
        for (int i = 0; i < valid; i++)
            for (int j = 0; j < d; j++) pooled[j] += x[i * d + j] * scores[i];
        poolNorm.Apply(pooled);
        var probabilities = classifier.Apply(pooled);
        Softmax(probabilities);
        return probabilities;
    }
}
