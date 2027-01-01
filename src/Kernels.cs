// C# adaptation of TinyASR under Apache-2.0. See NOTICE.md for source and changes.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Int4;

public sealed unsafe partial class Int4Matrix
{
    // Value-type specialization lets the JIT remove unused accumulators for partial row tiles.
    private interface IRows { static abstract int Count { get; } }
    private readonly struct R1 : IRows { public static int Count => 1; }
    private readonly struct R2 : IRows { public static int Count => 2; }
    private readonly struct R3 : IRows { public static int Count => 3; }
    private readonly struct R4 : IRows { public static int Count => 4; }

    private void Run(Activations a, int rows, byte* w, float* sw, float* bias, float* output)
    {
        if (Kernel == Kernel.Scalar)
        {
            Scalar(a, rows, w, sw, bias, output);
            return;
        }

        int j = 0;
        if (Kernel == Kernel.Avx512)
        {
            for (; j + 32 <= n; j += 32, w += 16 * k, sw += 32 * groups)
            {
                float* b = bias == null ? null : bias + j;
                int r = 0;
                for (; r + 4 <= rows; r += 4)
                    DoubleWide<R4>(a, r, w, sw, b, output + r * n + j);
                switch (rows - r)
                {
                    case 3: DoubleWide<R3>(a, r, w, sw, b, output + r * n + j); break;
                    case 2: DoubleWide<R2>(a, r, w, sw, b, output + r * n + j); break;
                    case 1: DoubleWide<R1>(a, r, w, sw, b, output + r * n + j); break;
                }
            }
        }
        for (; j < n; j += width, w += width * (k / 2), sw += width * groups)
        {
            int cols = Math.Min(width, n - j);
            float* b = bias == null ? null : bias + j;
            int r = 0;
            for (; r + 4 <= rows; r += 4)
                Tile<R4>(a, r, w, sw, b, output + r * n + j, cols);
            switch (rows - r)
            {
                case 3: Tile<R3>(a, r, w, sw, b, output + r * n + j, cols); break;
                case 2: Tile<R2>(a, r, w, sw, b, output + r * n + j, cols); break;
                case 1: Tile<R1>(a, r, w, sw, b, output + r * n + j, cols); break;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Tile<R>(Activations a, int row, byte* w, float* sw, float* b, float* y, int cols)
        where R : struct, IRows
    {
        if (Kernel == Kernel.Avx512) Wide<R>(a, row, w, sw, b, y, cols);
        else if (Kernel == Kernel.AvxVnni) Narrow<R, Vnni256>(a, row, w, sw, b, y, cols);
        else if (Kernel == Kernel.Vector128) Portable<R>(a, row, w, sw, b, y, cols);
        else if (group <= 64) Narrow<R, ShortPairs>(a, row, w, sw, b, y, cols);
        else Narrow<R, LongPairs>(a, row, w, sw, b, y, cols);
    }

    private void Scalar(Activations a, int rows, byte* w, float* sw, float* b, float* y)
    {
        for (int r = 0; r < rows; r++)
        for (int j = 0; j < n; j++)
        {
            int lane = j % width, panel = j - lane;
            byte* p = w + panel * (k / 2) + lane * 4;
            float acc = 0;
            for (int c = 0; c < groups; c++)
            {
                int i = r * groups + c;
                sbyte* q = a.Q + i * group;
                int dot = -a.Offset[i];
                for (int t = 0; t < group; t += 8, p += width * 4)
                    for (int l = 0; l < 4; l++)
                        dot += (p[l] & 15) * q[t + l] + (p[l] >> 4) * q[t + l + 4];
                acc += (dot << 4) * (a.Scale[i] * sw[panel * groups + c * width + lane]);
            }
            y[r * n + j] = acc + (b == null ? 0 : b[j]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> Dot(Vector512<int> sum, Vector512<byte> lo, Vector512<byte> hi, int* q)
    {
        sum = AvxVnni.V512.MultiplyWideningAndAdd(sum, lo, Vector512.Create(q[0]).AsSByte());
        return AvxVnni.V512.MultiplyWideningAndAdd(sum, hi, Vector512.Create(q[1]).AsSByte());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Scale(Vector512<int> sum, Activations a, int i, Vector512<float> sw)
    {
        var d = (sum - Vector512.Create(a.Offset[i])) << 4;
        return Avx512F.ConvertToVector512Single(d) * (sw * a.Scale[i]);
    }

    private void Wide<R>(Activations a, int row, byte* w, float* sw, float* b, float* y, int cols)
        where R : struct, IRows
    {
        nint stride = k / 4;
        int ng = groups, g = group;
        int* q = (int*)a.Q + row * stride;
        var f0 = Vector512<float>.Zero;
        var f1 = f0; var f2 = f0; var f3 = f0;
        var mask = Vector512.Create((byte)15);
        for (int i = row * ng, end = i + ng; i < end; i++, sw += 16)
        {
            var d0 = Vector512<int>.Zero;
            var d1 = d0; var d2 = d0; var d3 = d0;
            for (int t = 0; t < g; t += 8, w += 64, q += 2)
            {
                var v = Vector512.LoadAligned(w);
                var lo = v & mask;
                var hi = (v.AsUInt16() >> 4).AsByte() & mask;
                d0 = Dot(d0, lo, hi, q);
                if (R.Count > 1) d1 = Dot(d1, lo, hi, q + stride);
                if (R.Count > 2) d2 = Dot(d2, lo, hi, q + stride * 2);
                if (R.Count > 3) d3 = Dot(d3, lo, hi, q + stride * 3);
            }
            var scales = Vector512.LoadAligned(sw);
            f0 += Scale(d0, a, i, scales);
            if (R.Count > 1) f1 += Scale(d1, a, i + ng, scales);
            if (R.Count > 2) f2 += Scale(d2, a, i + ng * 2, scales);
            if (R.Count > 3) f3 += Scale(d3, a, i + ng * 3, scales);
        }
        var lanes = Vector512.LessThan(Vector512<int>.Indices, Vector512.Create(cols)).AsSingle();
        var bias = b == null ? Vector512<float>.Zero : Avx512F.MaskLoad(b, lanes, default);
        Avx512F.MaskStore(y, lanes, f0 + bias);
        if (R.Count > 1) Avx512F.MaskStore(y + n, lanes, f1 + bias);
        if (R.Count > 2) Avx512F.MaskStore(y + n * 2, lanes, f2 + bias);
        if (R.Count > 3) Avx512F.MaskStore(y + n * 3, lanes, f3 + bias);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Pair(Vector256<byte> lo, Vector256<byte> hi, int* q) =>
        Avx2.MultiplyAddAdjacent(lo, Vector256.Create(q[0]).AsSByte()) +
        Avx2.MultiplyAddAdjacent(hi, Vector256.Create(q[1]).AsSByte());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Scale(Vector256<int> sum, Activations a, int i, Vector256<float> sw)
    {
        return Avx.ConvertToVector256Single(sum) * (sw * a.Scale[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Accumulate<R>(ref Vector256<short> p0, ref Vector256<short> p1,
        ref Vector256<short> p2, ref Vector256<short> p3, Vector256<byte> mask,
        byte* w, int* q, nint stride) where R : struct, IRows
    {
        var v = Vector256.LoadAligned(w);
        var lo = v & mask;
        var hi = (v.AsUInt16() >> 4).AsByte() & mask;
        p0 += Pair(lo, hi, q);
        if (R.Count > 1) p1 += Pair(lo, hi, q + stride);
        if (R.Count > 2) p2 += Pair(lo, hi, q + stride * 2);
        if (R.Count > 3) p3 += Pair(lo, hi, q + stride * 3);
    }

    private readonly struct ShortPairs;
    private readonly struct LongPairs;
    private readonly struct Vnni256;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Dot(Vector256<int> sum, Vector256<byte> lo, Vector256<byte> hi, int* q)
    {
        sum = AvxVnni.MultiplyWideningAndAdd(sum, lo, Vector256.Create(q[0]).AsSByte());
        return AvxVnni.MultiplyWideningAndAdd(sum, hi, Vector256.Create(q[1]).AsSByte());
    }

    private void Narrow<R, T>(Activations a, int row, byte* w, float* sw, float* b, float* y, int cols)
        where R : struct, IRows
    {
        nint stride = k / 4;
        int ng = groups, g = group;
        int* q = (int*)a.Q + row * stride;
        var f0 = Vector256<float>.Zero;
        var f1 = f0; var f2 = f0; var f3 = f0;
        var mask = Vector256.Create((byte)15);
        var factors = Vector256.Create((short)16);
        for (int i = row * ng, end = i + ng; i < end; i++, sw += 8)
        {
            var d0 = Vector256<int>.Zero;
            var d1 = d0; var d2 = d0; var d3 = d0;
            if (typeof(T) == typeof(Vnni256))
            {
                for (int t = 0; t < g; t += 8, w += 32, q += 2)
                {
                    var v = Vector256.LoadAligned(w);
                    var lo = v & mask;
                    var hi = (v.AsUInt16() >> 4).AsByte() & mask;
                    d0 = Dot(d0, lo, hi, q);
                    if (R.Count > 1) d1 = Dot(d1, lo, hi, q + stride);
                    if (R.Count > 2) d2 = Dot(d2, lo, hi, q + stride * 2);
                    if (R.Count > 3) d3 = Dot(d3, lo, hi, q + stride * 3);
                }
                d0 = (d0 - Vector256.Create(a.Offset[i])) << 4;
                if (R.Count > 1) d1 = (d1 - Vector256.Create(a.Offset[i + ng])) << 4;
                if (R.Count > 2) d2 = (d2 - Vector256.Create(a.Offset[i + ng * 2])) << 4;
                if (R.Count > 3) d3 = (d3 - Vector256.Create(a.Offset[i + ng * 3])) << 4;
            }
            else if (typeof(T) == typeof(ShortPairs))
            {
                // Initial offset cancels the 8-code bias modulo 2^16. After correction,
                // each lane is bounded by 32 * 8 * 127 = 32512, including all -8 weights.
                var p0 = Vector256.Create(a.Offset[i]).AsInt16();
                var p1 = R.Count > 1 ? Vector256.Create(a.Offset[i + ng]).AsInt16() : default;
                var p2 = R.Count > 2 ? Vector256.Create(a.Offset[i + ng * 2]).AsInt16() : default;
                var p3 = R.Count > 3 ? Vector256.Create(a.Offset[i + ng * 3]).AsInt16() : default;
                for (int t = 0; t < g; t += 16, w += 64, q += 4)
                {
                    Accumulate<R>(ref p0, ref p1, ref p2, ref p3, mask, w, q, stride);
                    Accumulate<R>(ref p0, ref p1, ref p2, ref p3, mask, w + 32, q + 2, stride);
                }
                d0 = Avx2.MultiplyAddAdjacent(p0, factors);
                if (R.Count > 1) d1 = Avx2.MultiplyAddAdjacent(p1, factors);
                if (R.Count > 2) d2 = Avx2.MultiplyAddAdjacent(p2, factors);
                if (R.Count > 3) d3 = Avx2.MultiplyAddAdjacent(p3, factors);
            }
            else
            {
                // Each int16 lane sees at most 16 products, bounded by 16 * 15 * 127.
                for (int start = 0; start < g; start += 32)
                {
                    var p0 = Vector256<short>.Zero;
                    var p1 = p0; var p2 = p0; var p3 = p0;
                    int stop = Math.Min(start + 32, g);
                    for (int t = start; t < stop; t += 8, w += 32, q += 2)
                    {
                        Accumulate<R>(ref p0, ref p1, ref p2, ref p3, mask, w, q, stride);
                    }
                    d0 += Avx2.MultiplyAddAdjacent(p0, factors);
                    if (R.Count > 1) d1 += Avx2.MultiplyAddAdjacent(p1, factors);
                    if (R.Count > 2) d2 += Avx2.MultiplyAddAdjacent(p2, factors);
                    if (R.Count > 3) d3 += Avx2.MultiplyAddAdjacent(p3, factors);
                }
                d0 -= Vector256.Create(a.Offset[i]) << 4;
                if (R.Count > 1) d1 -= Vector256.Create(a.Offset[i + ng]) << 4;
                if (R.Count > 2) d2 -= Vector256.Create(a.Offset[i + ng * 2]) << 4;
                if (R.Count > 3) d3 -= Vector256.Create(a.Offset[i + ng * 3]) << 4;
            }
            var scales = Vector256.LoadAligned(sw);
            f0 += Scale(d0, a, i, scales);
            if (R.Count > 1) f1 += Scale(d1, a, i + ng, scales);
            if (R.Count > 2) f2 += Scale(d2, a, i + ng * 2, scales);
            if (R.Count > 3) f3 += Scale(d3, a, i + ng * 3, scales);
        }
        if (cols == 8)
        {
            var fullBias = b == null ? Vector256<float>.Zero : Vector256.Load(b);
            (f0 + fullBias).Store(y);
            if (R.Count > 1) (f1 + fullBias).Store(y + n);
            if (R.Count > 2) (f2 + fullBias).Store(y + n * 2);
            if (R.Count > 3) (f3 + fullBias).Store(y + n * 3);
            return;
        }
        var lanes = Vector256.LessThan(Vector256<int>.Indices, Vector256.Create(cols)).AsSingle();
        var bias = b == null ? Vector256<float>.Zero : Avx.MaskLoad(b, lanes);
        Avx.MaskStore(y, lanes, f0 + bias);
        if (R.Count > 1) Avx.MaskStore(y + n, lanes, f1 + bias);
        if (R.Count > 2) Avx.MaskStore(y + n * 2, lanes, f2 + bias);
        if (R.Count > 3) Avx.MaskStore(y + n * 3, lanes, f3 + bias);
    }


    // Process two 16-output panels per activation broadcast.
    private void DoubleWide<R>(Activations a, int row, byte* w, float* sw, float* b, float* y)
        where R : struct, IRows
    {
        int ng = groups, g = group;
        nint stride = k / 4;
        int* q = (int*)a.Q + row * stride;
        nint next = 8 * k;
        var mask = Vector512.Create((byte)15);
        var f0 = Vector512<float>.Zero;
        var f1 = Vector512<float>.Zero;
        var f2 = Vector512<float>.Zero;
        var f3 = Vector512<float>.Zero;
        var f4 = Vector512<float>.Zero;
        var f5 = Vector512<float>.Zero;
        var f6 = Vector512<float>.Zero;
        var f7 = Vector512<float>.Zero;
        for (int i = row * ng, end = i + ng; i < end; i++, sw += 16)
        {
            var d0 = Vector512<int>.Zero;
            var d1 = Vector512<int>.Zero;
            var d2 = Vector512<int>.Zero;
            var d3 = Vector512<int>.Zero;
            var d4 = Vector512<int>.Zero;
            var d5 = Vector512<int>.Zero;
            var d6 = Vector512<int>.Zero;
            var d7 = Vector512<int>.Zero;
            for (int t = 0; t < g; t += 8, w += 64, q += 2)
            {
                var left = Vector512.LoadAligned(w);
                var right = Vector512.LoadAligned(w + next);
                var l0 = left & mask;
                var r0 = right & mask;
                var l1 = (left.AsUInt16() >> 4).AsByte() & mask;
                var r1 = (right.AsUInt16() >> 4).AsByte() & mask;
                DotPair(ref d0, ref d1, l0, r0, l1, r1, q);
                if (R.Count > 1) DotPair(ref d2, ref d3, l0, r0, l1, r1, q + stride * 1);
                if (R.Count > 2) DotPair(ref d4, ref d5, l0, r0, l1, r1, q + stride * 2);
                if (R.Count > 3) DotPair(ref d6, ref d7, l0, r0, l1, r1, q + stride * 3);
            }
            var s0 = Vector512.LoadAligned(sw);
            var s1 = Vector512.LoadAligned(sw + ng * 16);
            f0 += Scale(d0, a, i, s0);
            f1 += Scale(d1, a, i, s1);
            if (R.Count > 1)
            {
                f2 += Scale(d2, a, i + ng, s0);
                f3 += Scale(d3, a, i + ng, s1);
            }
            if (R.Count > 2)
            {
                f4 += Scale(d4, a, i + ng * 2, s0);
                f5 += Scale(d5, a, i + ng * 2, s1);
            }
            if (R.Count > 3)
            {
                f6 += Scale(d6, a, i + ng * 3, s0);
                f7 += Scale(d7, a, i + ng * 3, s1);
            }
        }
        var b0 = b == null ? Vector512<float>.Zero : Vector512.Load(b);
        var b1 = b == null ? Vector512<float>.Zero : Vector512.Load(b + 16);
        (f0 + b0).Store(y);
        (f1 + b1).Store(y + 16);
        if (R.Count > 1)
        {
            (f2 + b0).Store(y + n);
            (f3 + b1).Store(y + n + 16);
        }
        if (R.Count > 2)
        {
            (f4 + b0).Store(y + n * 2);
            (f5 + b1).Store(y + n * 2 + 16);
        }
        if (R.Count > 3)
        {
            (f6 + b0).Store(y + n * 3);
            (f7 + b1).Store(y + n * 3 + 16);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DotPair(ref Vector512<int> left, ref Vector512<int> right,
        Vector512<byte> l0, Vector512<byte> r0, Vector512<byte> l1, Vector512<byte> r1, int* q)
    {
        var x = Vector512.Create(q[0]).AsSByte();
        var y = Vector512.Create(q[1]).AsSByte();
        left = AvxVnni.V512.MultiplyWideningAndAdd(left, l0, x);
        right = AvxVnni.V512.MultiplyWideningAndAdd(right, r0, x);
        left = AvxVnni.V512.MultiplyWideningAndAdd(left, l1, y);
        right = AvxVnni.V512.MultiplyWideningAndAdd(right, r1, y);
    }
}
