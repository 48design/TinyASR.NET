// Adapted from TinyASR's x86 integer projections, Apache-2.0.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;

namespace TinyAsr;

internal sealed class Int8Projection
{
    readonly int n, k;
    readonly byte[] panels;
    readonly float[] scales;

    internal Int8Projection(byte[] weights, float[] scales, int inputs, bool conv3 = false, bool prepacked = false)
    {
        k = inputs;
        n = scales.Length;
        if ((k & 7) != 0 || k is <= 0 or > 4096 || n % 16 != 0 || (long)n * k != weights.Length || (conv3 && k % 9 != 0))
            throw new InvalidDataException("Invalid INT8 projection dimensions");
        this.scales = scales;
        if (prepacked) { panels = weights; return; }
        if (conv3)
        {
            // Im2col copies three neighboring pixels in one pass. Change CHW to HWC once.
            var reordered = new byte[weights.Length];
            for (int j = 0; j < n; j++)
                for (int i = 0; i < k; i++)
                    reordered[j * k + i] = weights[j * k + i % (k / 9) * 9 + i / (k / 9)];
            weights = reordered;
        }
        if (!AvxVnni.V512.IsSupported)
        {
            if (!Avx2.IsSupported) { panels = weights; return; }
            panels = new byte[weights.Length];
            for (int j = 0; j < n; j++)
                for (int i = 0; i < k; i++)
                    panels[(j & ~7) * k + i / 4 * 32 + j % 8 * 4 + i % 4] = weights[j * k + i];
            return;
        }
        panels = new byte[weights.Length];
        for (int j = 0; j < n; j++)
            for (int i = 0; i < k; i++)
                panels[(j / 16) * 16 * k + i / 4 * 64 + j % 16 * 4 + i % 4] = (byte)(weights[j * k + i] ^ 128);
    }

    internal void WritePacked(Stream stream)
    {
        stream.Write(panels);
        stream.Write(MemoryMarshal.AsBytes(scales.AsSpan()));
    }

    static float Quantize(ref float x, ref int dst, int width, out int offset)
    {
        int aligned = width & ~15;
        var mx = Vector512<float>.Zero;
        for (int j = 0; j < aligned; j += 16)
            mx = Avx512F.Max(Vector512.Abs(Vector512.LoadUnsafe(ref x, (nuint)j)), mx);
        var m = Avx.Max(mx.GetLower(), mx.GetUpper());
        if (aligned != width)
            m = Avx.Max(Vector256.Abs(Vector256.LoadUnsafe(ref x, (nuint)aligned)), m);
        var v = Sse.Max(m.GetLower(), m.GetUpper());
        v = Sse.Max(v, Sse.Shuffle(v, v, 0x4e));
        float max = Sse.MaxScalar(v, Sse.Shuffle(v, v, 0xb1)).ToScalar();
        var inv = Vector512.Create(max == 0 ? 0f : 127f / max);
        var sum = Vector512<int>.Zero;
        for (int j = 0; j < aligned; j += 16)
        {
            var r = Vector512.LoadUnsafe(ref x, (nuint)j) * inv;
            var t = Avx512F.ConvertToVector512Int32WithTruncation(r + Vector512.CopySign(Vector512.Create(.5f), r));
            sum += t;
            Avx512F.ConvertToVector128SByte(t).AsInt32().StoreUnsafe(ref dst, (nuint)(j / 4));
        }
        if (aligned != width)
        {
            var r = Vector256.LoadUnsafe(ref x, (nuint)aligned) * inv.GetLower();
            var t = Avx.ConvertToVector256Int32WithTruncation(r + Vector256.CopySign(Vector256.Create(.5f), r));
            var values = Vector512.Create(t, Vector256<int>.Zero);
            sum += values;
            Avx512F.ConvertToVector128SByte(values).AsInt32().GetLower().StoreUnsafe(ref dst, (nuint)(aligned / 4));
        }
        offset = Vector512.Sum(sum) * 128;
        return max / 127;
    }

    internal void Run(Span<float> x, Span<float> y, float[]? bias)
    {
        if (x.Length % k != 0 || y.Length != (long)x.Length / k * n || bias is not null && bias.Length < n)
            throw new InvalidDataException("Invalid INT8 projection buffers");
        if (!AvxVnni.V512.IsSupported)
        {
            if (Avx2.IsSupported) Run256(x, y, bias);
            else Portable(x, y, bias);
            return;
        }
        int width = k, stride = n, size = width / 4, rows = x.Length / width;
        Span<int> codes = stackalloc int[size * 6];
        Span<float> scale = stackalloc float[6];
        Span<int> offset = stackalloc int[6];
        ref int a = ref MemoryMarshal.GetReference(codes);
        int i = 0;
        for (; i <= rows - 6; i += 6)
        {
            for (int r = 0; r < 6; r++)
                scale[r] = Quantize(ref x[(i + r) * width], ref codes[r * size], width, out offset[r]);
            for (int j = 0; j < stride; j += 16)
            {
                var s0 = Vector512<int>.Zero;
                var s1 = s0; var s2 = s0; var s3 = s0; var s4 = s0; var s5 = s0;
                ref byte panel = ref panels[j * width];
                for (int p = 0; p < size; p++)
                {
                    var weights = Vector512.LoadUnsafe(ref panel, (nuint)(p * 64));
                    s0 = AvxVnni.V512.MultiplyWideningAndAdd(s0, weights, Vector512.Create(Unsafe.Add(ref a, p)).AsSByte());
                    s1 = AvxVnni.V512.MultiplyWideningAndAdd(s1, weights, Vector512.Create(Unsafe.Add(ref a, p + size)).AsSByte());
                    s2 = AvxVnni.V512.MultiplyWideningAndAdd(s2, weights, Vector512.Create(Unsafe.Add(ref a, p + size * 2)).AsSByte());
                    s3 = AvxVnni.V512.MultiplyWideningAndAdd(s3, weights, Vector512.Create(Unsafe.Add(ref a, p + size * 3)).AsSByte());
                    s4 = AvxVnni.V512.MultiplyWideningAndAdd(s4, weights, Vector512.Create(Unsafe.Add(ref a, p + size * 4)).AsSByte());
                    s5 = AvxVnni.V512.MultiplyWideningAndAdd(s5, weights, Vector512.Create(Unsafe.Add(ref a, p + size * 5)).AsSByte());
                }
                var coeff = Vector512.LoadUnsafe(ref scales[j]);
                var b = bias is null ? default : Vector512.LoadUnsafe(ref bias[j]);
                int dst = i * stride + j;
                (Vector512.ConvertToSingle(s0 - Vector512.Create(offset[0])) * (coeff * scale[0]) + b).StoreUnsafe(ref y[dst]);
                (Vector512.ConvertToSingle(s1 - Vector512.Create(offset[1])) * (coeff * scale[1]) + b).StoreUnsafe(ref y[dst + stride]);
                (Vector512.ConvertToSingle(s2 - Vector512.Create(offset[2])) * (coeff * scale[2]) + b).StoreUnsafe(ref y[dst + 2 * stride]);
                (Vector512.ConvertToSingle(s3 - Vector512.Create(offset[3])) * (coeff * scale[3]) + b).StoreUnsafe(ref y[dst + 3 * stride]);
                (Vector512.ConvertToSingle(s4 - Vector512.Create(offset[4])) * (coeff * scale[4]) + b).StoreUnsafe(ref y[dst + 4 * stride]);
                (Vector512.ConvertToSingle(s5 - Vector512.Create(offset[5])) * (coeff * scale[5]) + b).StoreUnsafe(ref y[dst + 5 * stride]);
            }
        }
        for (; i < rows; i++)
        {
            float factor = Quantize(ref x[i * width], ref a, width, out int shift);
            for (int j = 0; j < stride; j += 16)
            {
                var lo = Vector512<int>.Zero;
                var hi = lo;
                ref byte panel = ref panels[j * width];
                for (int p = 0; p < size; p += 2)
                {
                    lo = AvxVnni.V512.MultiplyWideningAndAdd(lo, Vector512.LoadUnsafe(ref panel, (nuint)(p * 64)), Vector512.Create(Unsafe.Add(ref a, p)).AsSByte());
                    hi = AvxVnni.V512.MultiplyWideningAndAdd(hi, Vector512.LoadUnsafe(ref panel, (nuint)(p * 64 + 64)), Vector512.Create(Unsafe.Add(ref a, p + 1)).AsSByte());
                }
                var f = Vector512.ConvertToSingle(lo + hi - Vector512.Create(shift)) * (Vector512.LoadUnsafe(ref scales[j]) * factor);
                if (bias != null) f += Vector512.LoadUnsafe(ref bias[j]);
                f.StoreUnsafe(ref y[i * stride + j]);
            }
        }
    }

    static float Quantize256(ref float x, ref int dst, int width)
    {
        var mx = Vector256<float>.Zero;
        for (int j = 0; j < width; j += 8)
            mx = Avx.Max(Vector256.Abs(Vector256.LoadUnsafe(ref x, (nuint)j)), mx);
        var pair = Sse.Max(mx.GetLower(), mx.GetUpper());
        pair = Sse.Max(pair, Sse.Shuffle(pair, pair, 0x4e));
        float max = Sse.MaxScalar(pair, Sse.Shuffle(pair, pair, 0xb1)).ToScalar();
        var inv = Vector256.Create(max == 0 ? 0f : 127f / max);
        for (int j = 0; j < width; j += 8)
        {
            var r = Vector256.LoadUnsafe(ref x, (nuint)j) * inv;
            var t = Avx.ConvertToVector256Int32WithTruncation(r + Vector256.CopySign(Vector256.Create(.5f), r));
            var words = Sse2.PackSignedSaturate(t.GetLower(), t.GetUpper());
            Sse2.PackSignedSaturate(words, words).AsInt32().GetLower().StoreUnsafe(ref dst, (nuint)(j / 4));
        }
        return max / 127;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<int> Dot256(Vector256<int> sum, Vector256<sbyte> w, int codes)
    {
        // Transfer weight signs to activations. The largest adjacent pair is 2 * 128 * 127.
        var activation = Avx2.Sign(Vector256.Create(codes).AsSByte(), w);
        if (AvxVnni.IsSupported)
            return AvxVnni.MultiplyWideningAndAdd(sum, Avx2.Abs(w), activation);
        var pairs = Avx2.MultiplyAddAdjacent(Avx2.Abs(w), activation);
        return sum + Avx2.MultiplyAddAdjacent(pairs, Vector256<short>.One);
    }

    void Run256(Span<float> input, Span<float> output, float[]? bias)
    {
        int width = k, stride = n, size = width / 4, rows = input.Length / width;
        Span<int> codes = stackalloc int[size * 4];
        Span<float> factors = stackalloc float[4];
        ref int a = ref MemoryMarshal.GetReference(codes);
        int i = 0;
        for (; i <= rows - 4; i += 4)
        {
            for (int r = 0; r < 4; r++)
                factors[r] = Quantize256(ref input[(i + r) * width], ref codes[r * size], width);
            for (int j = 0; j < stride; j += 8)
            {
                var s0 = Vector256<int>.Zero;
                var s1 = s0; var s2 = s0; var s3 = s0;
                ref byte panel = ref panels[j * width];
                for (int p = 0; p < size; p++)
                {
                    var weights = Vector256.LoadUnsafe(ref panel, (nuint)(p * 32)).AsSByte();
                    s0 = Dot256(s0, weights, Unsafe.Add(ref a, p));
                    s1 = Dot256(s1, weights, Unsafe.Add(ref a, p + size));
                    s2 = Dot256(s2, weights, Unsafe.Add(ref a, p + 2 * size));
                    s3 = Dot256(s3, weights, Unsafe.Add(ref a, p + 3 * size));
                }
                var coeff = Vector256.LoadUnsafe(ref scales[j]);
                var b = bias is null ? default : Vector256.LoadUnsafe(ref bias[j]);
                int dst = i * stride + j;
                (Vector256.ConvertToSingle(s0) * (coeff * factors[0]) + b).StoreUnsafe(ref output[dst]);
                (Vector256.ConvertToSingle(s1) * (coeff * factors[1]) + b).StoreUnsafe(ref output[dst + stride]);
                (Vector256.ConvertToSingle(s2) * (coeff * factors[2]) + b).StoreUnsafe(ref output[dst + 2 * stride]);
                (Vector256.ConvertToSingle(s3) * (coeff * factors[3]) + b).StoreUnsafe(ref output[dst + 3 * stride]);
            }
        }
        for (; i < rows; i++)
        {
            float factor = Quantize256(ref input[i * width], ref a, width);
            for (int j = 0; j < stride; j += 8)
            {
                var lo = Vector256<int>.Zero;
                var hi = lo;
                ref byte panel = ref panels[j * width];
                for (int p = 0; p < size; p += 2)
                {
                    lo = Dot256(lo, Vector256.LoadUnsafe(ref panel, (nuint)(p * 32)).AsSByte(), Unsafe.Add(ref a, p));
                    hi = Dot256(hi, Vector256.LoadUnsafe(ref panel, (nuint)(p * 32 + 32)).AsSByte(), Unsafe.Add(ref a, p + 1));
                }
                var value = Vector256.ConvertToSingle(lo + hi) * (Vector256.LoadUnsafe(ref scales[j]) * factor);
                if (bias != null) value += Vector256.LoadUnsafe(ref bias[j]);
                value.StoreUnsafe(ref output[i * stride + j]);
            }
        }
    }

    void Portable(Span<float> x, Span<float> y, float[]? bias)
    {
        Span<sbyte> codes = stackalloc sbyte[k];
        for (int i = 0; i < x.Length / k; i++)
        {
            var a = x.Slice(i * k, k);
            float max = 0;
            foreach (float v in a) max = MathF.Max(max, MathF.Abs(v));
            float inv = max == 0 ? 0 : 127 / max;
            for (int j = 0; j < k; j++)
            {
                float v = a[j] * inv;
                codes[j] = (sbyte)(v + MathF.CopySign(.5f, v));
            }
            for (int j = 0; j < n; j++)
            {
                int dot = 0, p = 0;
                for (; p < k; p++) dot += codes[p] * (sbyte)panels[j * k + p];
                y[i * n + j] = dot * (scales[j] * (max / 127)) + (bias?[j] ?? 0);
            }
        }
    }
}
