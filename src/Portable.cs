// C# adaptation of TinyASR under Apache-2.0. See NOTICE.md for source and changes.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Int4;

public sealed unsafe partial class Int4Matrix
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> FourDots(Vector128<int> sum, Vector128<byte> lo, Vector128<byte> hi, sbyte* q)
    {
        if (Dp.IsSupported)
        {
            // Each packed nibble is in [0,15], so SDOT can interpret it as signed.
            var x = Vector64.Load(q);
            sum = Dp.DotProductBySelectedQuadruplet(sum, lo.AsSByte(), x, 0);
            return Dp.DotProductBySelectedQuadruplet(sum, hi.AsSByte(), x, 1);
        }
        if (Ssse3.IsSupported)
        {
            var a = Ssse3.MultiplyAddAdjacent(lo, Vector128.Create(*(int*)q).AsSByte());
            var b = Ssse3.MultiplyAddAdjacent(hi, Vector128.Create(*(int*)(q + 4)).AsSByte());
            return sum + Sse2.MultiplyAddAdjacent(a + b, Vector128<short>.One);
        }
        return sum + Dot4(lo.AsInt32(), q) + Dot4(hi.AsInt32(), q + 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> Dot4(Vector128<int> x, sbyte* q)
    {
        var mask = Vector128.Create(15);
        return (x & mask) * q[0] + ((x >> 8) & mask) * q[1] + ((x >> 16) & mask) * q[2] + (x >> 24) * q[3];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Rescale(Vector128<int> dot, Activations a, int i, Vector128<float> scales)
    {
        var centered = (dot - Vector128.Create(a.Offset[i])) << 4;
        return Vector128.ConvertToSingle(centered) * (scales * a.Scale[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Write4(Vector128<float> value, float* output, float* bias, int count)
    {
        if (count >= 4)
        {
            if (bias != null) value += Vector128.Load(bias);
            value.Store(output);
        }
        else
            for (int c = 0; c < count; c++) output[c] = value[c] + (bias == null ? 0 : bias[c]);
    }

    // Each 8-lane weight panel supplies two 4-lane vectors for up to four input rows.
    void Portable<R>(Activations a, int row, byte* w, float* sw, float* b, float* y, int cols)
        where R : struct, IRows
    {
        int ng = groups, g = group, stride = k;
        sbyte* q = a.Q + row * stride;
        var mask = Vector128.Create((byte)15);
        var f0 = Vector128<float>.Zero;
        var f1 = f0; var f2 = f0; var f3 = f0;
        var f4 = f0; var f5 = f0; var f6 = f0; var f7 = f0;
        for (int i = row * ng, end = i + ng; i < end; i++, sw += 8)
        {
            var d0 = Vector128<int>.Zero;
            var d1 = d0; var d2 = d0; var d3 = d0;
            var d4 = d0; var d5 = d0; var d6 = d0; var d7 = d0;
            for (int t = 0; t < g; t += 8, w += 32, q += 8)
            {
                var left = Vector128.LoadAligned(w);
                var right = Vector128.LoadAligned(w + 16);
                var l0 = left & mask;
                var r0 = right & mask;
                var l1 = (left.AsUInt16() >> 4).AsByte() & mask;
                var r1 = (right.AsUInt16() >> 4).AsByte() & mask;
                d0 = FourDots(d0, l0, l1, q);
                d1 = FourDots(d1, r0, r1, q);
                if (R.Count > 1)
                {
                    d2 = FourDots(d2, l0, l1, q + stride);
                    d3 = FourDots(d3, r0, r1, q + stride);
                }
                if (R.Count > 2)
                {
                    d4 = FourDots(d4, l0, l1, q + 2 * stride);
                    d5 = FourDots(d5, r0, r1, q + 2 * stride);
                }
                if (R.Count > 3)
                {
                    d6 = FourDots(d6, l0, l1, q + 3 * stride);
                    d7 = FourDots(d7, r0, r1, q + 3 * stride);
                }
            }
            var s0 = Vector128.LoadAligned(sw);
            var s1 = Vector128.LoadAligned(sw + 4);
            f0 += Rescale(d0, a, i, s0);
            f1 += Rescale(d1, a, i, s1);
            if (R.Count > 1)
            {
                f2 += Rescale(d2, a, i + ng, s0);
                f3 += Rescale(d3, a, i + ng, s1);
            }
            if (R.Count > 2)
            {
                f4 += Rescale(d4, a, i + 2 * ng, s0);
                f5 += Rescale(d5, a, i + 2 * ng, s1);
            }
            if (R.Count > 3)
            {
                f6 += Rescale(d6, a, i + 3 * ng, s0);
                f7 += Rescale(d7, a, i + 3 * ng, s1);
            }
        }
        Write4(f0, y, b, cols);
        if (R.Count > 1) Write4(f2, y + n, b, cols);
        if (R.Count > 2) Write4(f4, y + 2 * n, b, cols);
        if (R.Count > 3) Write4(f6, y + 3 * n, b, cols);
        if (cols <= 4) return;
        if (b != null) b += 4;
        y += 4;
        cols -= 4;
        Write4(f1, y, b, cols);
        if (R.Count > 1) Write4(f3, y + n, b, cols);
        if (R.Count > 2) Write4(f5, y + 2 * n, b, cols);
        if (R.Count > 3) Write4(f7, y + 3 * n, b, cols);
    }
}
