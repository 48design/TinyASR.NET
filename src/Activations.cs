// C# adaptation of TinyASR under Apache-2.0. See NOTICE.md for source and changes.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Int4;

internal readonly unsafe struct Activations(int* buffer, int k, int groups)
{
    internal readonly sbyte* Q = (sbyte*)buffer;
    internal readonly float* Scale = (float*)(buffer + Int4Workspace.Rows * (k / 4));
    internal readonly int* Offset = buffer + Int4Workspace.Rows * (k / 4 + groups);

    public void Quantize(float* x, int count, int g, Kernel kernel)
    {
        switch (kernel)
        {
            case Kernel.Avx512: Wide(x, count, g); break;
            case Kernel.AvxVnni:
            case Kernel.Avx2: Narrow(x, count, g, kernel == Kernel.Avx2 && g <= 64); break;
            default: Scalar(x, count, g); break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Max(Vector256<float> v)
    {
        Vector128<float> t = Sse.Max(v.GetLower(), v.GetUpper());
        t = Sse.Max(t, Sse.Shuffle(t, t, 0x4e));
        return Sse.MaxScalar(t, Sse.Shuffle(t, t, 0xb1)).ToScalar();
    }

    private void Wide(float* x, int count, int g)
    {
        sbyte* q = Q;
        for (int i = 0; i < count; i++, x += g, q += g)
        {
            var mx = Vector512<float>.Zero;
            for (int j = 0; j < g; j += 16)
                mx = Avx512F.Max(Vector512.Abs(Vector512.Load(x + j)), mx);
            float max = Max(Avx.Max(mx.GetLower(), mx.GetUpper()));
            var inv = Vector512.Create(max == 0 ? 0f : 127f / max);
            var sum = Vector512<int>.Zero;
            for (int j = 0; j < g; j += 16)
            {
                var r = Vector512.Load(x + j) * inv;
                var t = Avx512F.ConvertToVector512Int32WithTruncation(r + Vector512.CopySign(Vector512.Create(.5f), r));
                sum += t;
                Avx512F.ConvertToVector128SByte(t).Store(q + j);
            }
            Scale[i] = max / 127f;
            Offset[i] = Vector512.Sum(sum) * 8;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Round(Vector256<float> r) =>
        Avx.ConvertToVector256Int32WithTruncation(r + Vector256.CopySign(Vector256.Create(.5f), r));

    private void Narrow(float* x, int count, int g, bool usePairs)
    {
        sbyte* q = Q;
        for (int i = 0; i < count; i++, x += g, q += g)
        {
            var mx = Vector256<float>.Zero;
            for (int j = 0; j < g; j += 8)
                mx = Avx.Max(Vector256.Abs(Vector256.Load(x + j)), mx);
            float max = Max(mx);
            var inv = Vector256.Create(max == 0 ? 0f : 127f / max);
            var sum = Vector256<int>.Zero;
            for (int j = 0; j < g; j += 16)
            {
                var a = Round(Vector256.Load(x + j) * inv);
                var b = Round(Vector256.Load(x + j + 8) * inv);
                sum += a + b;
                var t = Avx2.Permute4x64(Avx2.PackSignedSaturate(a, b).AsInt64(), 0xd8).AsInt16();
                Sse2.PackSignedSaturate(t.GetLower(), t.GetUpper()).Store(q + j);
            }
            Scale[i] = max / 127f;
            if (usePairs)
            {
                // Correct each adjacent pair independently before widening to int32.
                var t = (sum.GetLower() + sum.GetUpper()) * -8;
                var pairs = Ssse3.HorizontalAdd(t, t);
                Offset[i] = Sse2.PackSignedSaturate(pairs, pairs).AsInt32().ToScalar();
            }
            else Offset[i] = Vector256.Sum(sum) * 8;
        }
    }

    private void Scalar(float* x, int count, int g)
    {
        for (int i = 0; i < count; i++, x += g)
        {
            float max = 0;
            for (int j = 0; j < g; j++) max = MathF.Max(max, MathF.Abs(x[j]));
            float inv = max == 0 ? 0 : 127f / max;
            int sum = 0;
            for (int j = 0; j < g; j++)
            {
                float v = x[j] * inv;
                sum += Q[i * g + j] = (sbyte)(v + MathF.CopySign(.5f, v));
            }
            Scale[i] = max / 127f;
            Offset[i] = sum * 8;
        }
    }
}
