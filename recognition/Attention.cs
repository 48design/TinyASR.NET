// Adapted from dkaraush/tinyasr model.rs under Apache-2.0.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static System.MathF;

namespace TinyAsr;

internal sealed partial class Encoder
{
    readonly Dictionary<(int Frames, int Left), float[]> positions = [];
    readonly Dictionary<(string Layer, int Frames), Tensor> projectedPositions = [];
    float[] attentionScratch = [];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<float> AttentionExp(Vector256<float> value)
    {
        var t = Vector256.Clamp(value * 1.44269504f, Vector256.Create(-126f), Vector256.Create(126f));
        var e = Vector256.Floor(t);
        var f = t - e;
        var poly = Vector256.Create(.009618129f) + f * .001333355f;
        poly = Vector256.Create(.05550411f) + f * poly;
        poly = Vector256.Create(.2402265f) + f * poly;
        poly = Vector256.Create(.6931472f) + f * poly;
        poly = Vector256<float>.One + f * poly;
        return ((Vector256.ConvertToInt32(e) + Vector256.Create(127)) << 23).AsSingle() * poly;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> AttentionExp(Vector512<float> value)
    {
        var t = Vector512.Clamp(value * 1.44269504f, Vector512.Create(-126f), Vector512.Create(126f));
        var e = Vector512.Floor(t);
        var f = t - e;
        var poly = Vector512.Create(.009618129f) + f * .001333355f;
        poly = Vector512.Create(.05550411f) + f * poly;
        poly = Vector512.Create(.2402265f) + f * poly;
        poly = Vector512.Create(.6931472f) + f * poly;
        poly = Vector512<float>.One + f * poly;
        return ((Vector512.ConvertToInt32(e) + Vector512.Create(127)) << 23).AsSingle() * poly;
    }

    static void Softmax(Span<float> a)
    {
        int count = Vector256.IsHardwareAccelerated ? a.Length & ~7 : 0;
        var highest = Vector256.Create(float.NegativeInfinity);
        for (int i = 0; i < count; i += 8)
            highest = Vector256.MaxNative(highest, Vector256.LoadUnsafe(ref a[i]));
        var half = Vector128.MaxNative(highest.GetLower(), highest.GetUpper());
        var pair = Vector128.MaxNative(half, Vector128.Shuffle(half, Vector128.Create(2, 3, 0, 1)));
        float max = Max(pair[0], pair[1]);
        for (int i = count; i < a.Length; i++) max = Max(max, a[i]);

        var sum = Vector256<float>.Zero;
        int next = 0;
        if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported)
        {
            for (; next <= count - 16; next += 16)
            {
                var e = AttentionExp(Vector512.LoadUnsafe(ref a[next]) - Vector512.Create(max));
                e.StoreUnsafe(ref a[next]);
                // Preserve the eight-lane reduction order across ISA paths.
                sum += e.GetLower();
                sum += e.GetUpper();
            }
        }
        for (; next < count; next += 8)
        {
            var e = AttentionExp(Vector256.LoadUnsafe(ref a[next]) - Vector256.Create(max));
            e.StoreUnsafe(ref a[next]);
            sum += e;
        }
        float total = Vector256.Sum(sum);
        for (int i = count; i < a.Length; i++) total += a[i] = Exp(a[i] - max);
        float inv = 1f / total;
        for (int i = 0; i < count; i += 8)
            (Vector256.LoadUnsafe(ref a[i]) * inv).StoreUnsafe(ref a[i]);
        for (int i = count; i < a.Length; i++) a[i] *= inv;
    }

    float[] Positions(int t, int l)
    {
        if (positions.TryGetValue((t, l), out var cached)) return cached;
        float[] pe = new float[(l + 2 * t - 1) * 48];
        for (int i = 0; i < pe.Length / 48; i++)
        {
            float v = i - l - t + 1, c = Sqrt(48);
            float a = Atan(c * Sign(v) * (Log(Abs(v) + c) - Log(c)) / (48 / Tau));
            for (int j = 0; j < 24; j++)
                (pe[i * 48 + 2 * j + 1], pe[i * 48 + 2 * j]) = SinCos(a * (j + 1));
            pe[i * 48 + 47] = 1;
        }
        positions[(t, l)] = pe;
        return pe;
    }

    float[] Attention(EncoderLayerKeys layer, Tensor x, int t, int h, float[] pe, int l)
    {
        var y = w.Project(layer.Attention, x);
        bool reuse = live && l == left;
        if (!reuse || !projectedPositions.TryGetValue((layer.Position, t), out var pos))
        {
            pos = w.Project(layer.Position, pe);
            if (reuse) projectedPositions[(layer.Position, t)] = pos;
        }
        int d = h * 32, width = 68 * h, tk = t + l;
        var keys = w.Temporary(t * d);
        for (int i = 0; i < t; i++) Array.Copy(y.Data, i * width + d, keys.Data, i * d, d);
        keys = Cache(layer.Attention, keys, left * d);
        if (y.Length != t * width || keys.Length != tk * d || pos.Length != (t + tk - 1) * 4 * h)
            throw new InvalidDataException("Invalid attention shape.");
        var a = w.AttentionBuffer(checked(h * t * tk));
        if (Vector256.IsHardwareAccelerated && t >= 8 && tk >= 16)
            Score(y.Data, keys.Data, pos.Data, a, t, tk, h);
        else
        {
            for (int head = 0; head < h; head++)
                for (int i = 0; i < t; i++)
                {
                    var row = a.AsSpan((head * t + i) * tk, tk);
                    for (int j = 0; j < tk; j++)
                        row[j] = Weights.Dot(y.Data, i * width + head * 32, keys.Data, j * d + head * 32, 32)
                            + Weights.Dot(y.Data, i * width + 2 * d + head * 4, pos.Data, ((t - 1 - i + j) * h + head) * 4, 4);
                    Softmax(row);
                }
        }
        w.Return(y);
        w.Return(keys);
        if (!reuse) w.Return(pos);
        return a;
    }

    void Mix(ProjectionKeys keys, Tensor x, float[] att, int t, int h, int l, bool nonlinear = false)
    {
        var v = w.Project(keys.Input, x);
        int d = v.Length / t / (nonlinear ? 3 : 1), size = d / h;
        bool blocked = Vector256.IsHardwareAccelerated && t >= 8 && (size == 12 || size % 16 == 0);
        var y = w.Temporary(d * t, !blocked);
        Tensor a = v;
        if (nonlinear)
        {
            a = w.Temporary(d * t);
            for (int i = 0; i < t; i++)
            {
                int j = 0, offset = i * 3 * d;
                if (Vector256.IsHardwareAccelerated)
                    for (; j <= d - 8; j += 8)
                    {
                        var e = AttentionExp(Vector256.LoadUnsafe(ref v[offset + j]) * 2f);
                        var tanh = Vector256<float>.One - Vector256.Create(2f) / (e + Vector256<float>.One);
                        (tanh * Vector256.LoadUnsafe(ref v[offset + d + j])).StoreUnsafe(ref a[i * d + j]);
                    }
                for (; j < d; j++) a[i * d + j] = Tanh(v[offset + j]) * v[offset + d + j];
            }
        }
        a = Cache(keys.Input, a, left * d);
        if (a.Length != (t + l) * d || att.Length < h * t * (t + l) || d != h * size)
            throw new InvalidDataException("Invalid value shape.");
        if (blocked)
            Weighted(att, a.Data, y.Data, t, t + l, h, size);
        else
        {
            for (int head = 0; head < h; head++)
                for (int i = 0; i < t; i++)
                    for (int j = 0; j < t + l; j++)
                    {
                        float f = att[(head * t + i) * (t + l) + j];
                        int b = i * d + head * size, c = j * d + head * size, k = 0;
                        for (; k <= size - Vector<float>.Count; k += Vector<float>.Count)
                            (new Vector<float>(y.Data, b + k) + new Vector<float>(a.Data, c + k) * f).CopyTo(y.Data, b + k);
                        for (; k < size; k++) y[b + k] += a[c + k] * f;
                    }
        }
        if (nonlinear)
            for (int i = 0; i < t; i++)
            {
                int j = 0, target = i * d, gate = (3 * i + 2) * d;
                for (; j <= d - Vector<float>.Count; j += Vector<float>.Count)
                    (new Vector<float>(y.Data, target + j) * new Vector<float>(v.Data, gate + j)).CopyTo(y.Data, target + j);
                for (; j < d; j++) y[target + j] *= v[gate + j];
            }
        w.Return(a);
        if (nonlinear) w.Return(v);
        Residual(keys, x, y);
    }

    // Reuse a 16-column panel for all queries. The last panel and last 8 rows may
    // overlap preceding ones, writing the same dot products without a padded result.
    void Score(float[] query, float[] keys, float[] pos, float[] output, int t, int tk, int heads)
    {
        int d = heads * 32, width = heads * 68, np = t + tk - 1;
        if (attentionScratch.Length < 4 * np) attentionScratch = new float[4 * np];
        var pt = attentionScratch;
        Span<float> panel = stackalloc float[16 * 32];
        for (int head = 0; head < heads; head++)
        {
            int offset = head * t * tk;
            for (int j = 0; j < tk; j += 16)
            {
                int col = Math.Min(j, tk - 16);
                for (int lane = 0; lane < 16; lane++)
                    for (int k = 0; k < 32; k++)
                        panel[k * 16 + lane] = keys[(col + lane) * d + head * 32 + k];
                Product(ref query[head * 32], width, ref panel[0], 32, ref output[offset + col], tk, t, false);
            }
            for (int n = 0; n < np; n++)
                for (int c = 0; c < 4; c++)
                    pt[c * np + n] = pos[(n * heads + head) * 4 + c];
            for (int i = 0; i < t; i++)
            {
                Span<float> row = output.AsSpan(offset + i * tk, tk);
                int q = i * width + 2 * d + head * 4;
                int j = 0;
                for (; j <= tk - 16; j += 16)
                {
                    int n = t - 1 - i + j;
                    var r = Vector512.LoadUnsafe(ref row[j]);
                    r += Vector512.LoadUnsafe(ref pt[n]) * query[q];
                    r += Vector512.LoadUnsafe(ref pt[n + np]) * query[q + 1];
                    r += Vector512.LoadUnsafe(ref pt[n + 2 * np]) * query[q + 2];
                    r += Vector512.LoadUnsafe(ref pt[n + 3 * np]) * query[q + 3];
                    r.StoreUnsafe(ref row[j]);
                }
                for (; j < tk; j++)
                    for (int c = 0; c < 4; c++)
                        row[j] += pt[t - 1 - i + j + c * np] * query[q + c];
                Softmax(row);
            }
        }
    }

    void Weighted(float[] att, float[] values, float[] output, int t, int tk, int heads, int size)
    {
        int d = heads * size;
        if (attentionScratch.Length < tk * 16) attentionScratch = new float[tk * 16];
        var panel = attentionScratch;
        for (int head = 0; head < heads; head++)
            for (int k = 0; k < size; k += 16)
            {
                int offset = head * size + k;
                for (int j = 0; j < tk; j++)
                {
                    int src = j * d + offset;
                    if (size == 12)
                    {
                        Vector256.LoadUnsafe(ref values[src]).StoreUnsafe(ref panel[j * 16]);
                        Vector128.LoadUnsafe(ref values[src + 8]).StoreUnsafe(ref panel[j * 16 + 8]);
                    }
                    else Vector512.LoadUnsafe(ref values[src]).StoreUnsafe(ref panel[j * 16]);
                }
                Product(ref att[head * t * tk], tk, ref panel[0], tk, ref output[offset], d, t, size == 12);
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Write(ref float output, Vector512<float> value, bool trim)
    {
        if (!trim) value.StoreUnsafe(ref output);
        else
        {
            value.GetLower().StoreUnsafe(ref output);
            value.GetUpper().GetLower().StoreUnsafe(ref output, 8);
        }
    }

    // One panel of the QK or WV product, with up to 8 rows sharing each load.
    static void Product(ref float x, int stride, ref float panel, int k, ref float y, int width, int rows, bool trim)
    {
        if (!Avx512F.IsSupported && Avx2.IsSupported && Fma.IsSupported)
        {
            Product256(ref x, stride, ref panel, k, ref y, width, rows, trim);
            return;
        }
        for (int i = 0; i < rows; i += 8)
        {
            int row = Math.Min(i, rows - 8);
            ref float r0 = ref Unsafe.Add(ref x, row * stride);
            ref float r1 = ref Unsafe.Add(ref r0, stride);
            ref float r2 = ref Unsafe.Add(ref r1, stride);
            ref float r3 = ref Unsafe.Add(ref r2, stride);
            ref float r4 = ref Unsafe.Add(ref r3, stride);
            ref float r5 = ref Unsafe.Add(ref r4, stride);
            ref float r6 = ref Unsafe.Add(ref r5, stride);
            ref float r7 = ref Unsafe.Add(ref r6, stride);
            var a = Vector512<float>.Zero;
            var b = a; var c = a; var d = a; var e = a; var f = a; var g = a; var h = a;
            for (nuint j = 0; j < (nuint)k; j++)
            {
                var v = Vector512.LoadUnsafe(ref panel, j * 16);
                a = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r0, j)), a);
                b = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r1, j)), b);
                c = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r2, j)), c);
                d = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r3, j)), d);
                e = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r4, j)), e);
                f = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r5, j)), f);
                g = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r6, j)), g);
                h = Vector512.MultiplyAddEstimate(v, Vector512.Create(Unsafe.Add(ref r7, j)), h);
            }
            int dest = row * width;
            Write(ref Unsafe.Add(ref y, dest), a, trim);
            Write(ref Unsafe.Add(ref y, dest + width), b, trim);
            Write(ref Unsafe.Add(ref y, dest + 2 * width), c, trim);
            Write(ref Unsafe.Add(ref y, dest + 3 * width), d, trim);
            Write(ref Unsafe.Add(ref y, dest + 4 * width), e, trim);
            Write(ref Unsafe.Add(ref y, dest + 5 * width), f, trim);
            Write(ref Unsafe.Add(ref y, dest + 6 * width), g, trim);
            Write(ref Unsafe.Add(ref y, dest + 7 * width), h, trim);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void WritePair(ref float result, Vector256<float> lo, Vector256<float> hi, bool trim)
    {
        lo.StoreUnsafe(ref result);
        if (trim) hi.GetLower().StoreUnsafe(ref result, 8);
        else hi.StoreUnsafe(ref result, 8);
    }

    // Splitting eight 512-bit accumulators spills registers on AVX2. Four rows
    // leave room for both halves of the panel and the activation broadcast.
    static void Product256(ref float x, int stride, ref float panel, int k, ref float y, int width, int rows, bool trim)
    {
        for (int i = 0; i < rows; i += 4)
        {
            int row = Math.Min(i, rows - 4);
            ref float r0 = ref Unsafe.Add(ref x, row * stride);
            ref float r1 = ref Unsafe.Add(ref r0, stride);
            ref float r2 = ref Unsafe.Add(ref r1, stride);
            ref float r3 = ref Unsafe.Add(ref r2, stride);
            var a0 = Vector256<float>.Zero;
            var a1 = a0; var a2 = a0; var a3 = a0;
            var b0 = a0; var b1 = a0; var b2 = a0; var b3 = a0;
            ref float rowData = ref panel;
            for (nuint j = 0; j < (nuint)k; j++)
            {
                var lo = Vector256.LoadUnsafe(ref rowData);
                var hi = Vector256.LoadUnsafe(ref rowData, 8);
                rowData = ref Unsafe.Add(ref rowData, 16);
                var v0 = Vector256.Create(Unsafe.Add(ref r0, j));
                a0 = Fma.MultiplyAdd(lo, v0, a0);
                b0 = Fma.MultiplyAdd(hi, v0, b0);
                var v1 = Vector256.Create(Unsafe.Add(ref r1, j));
                a1 = Fma.MultiplyAdd(lo, v1, a1);
                b1 = Fma.MultiplyAdd(hi, v1, b1);
                var v2 = Vector256.Create(Unsafe.Add(ref r2, j));
                a2 = Fma.MultiplyAdd(lo, v2, a2);
                b2 = Fma.MultiplyAdd(hi, v2, b2);
                var v3 = Vector256.Create(Unsafe.Add(ref r3, j));
                a3 = Fma.MultiplyAdd(lo, v3, a3);
                b3 = Fma.MultiplyAdd(hi, v3, b3);
            }
            int dest = row * width;
            WritePair(ref Unsafe.Add(ref y, dest), a0, b0, trim);
            WritePair(ref Unsafe.Add(ref y, dest + width), a1, b1, trim);
            WritePair(ref Unsafe.Add(ref y, dest + 2 * width), a2, b2, trim);
            WritePair(ref Unsafe.Add(ref y, dest + 3 * width), a3, b3, trim);
        }
    }
}
