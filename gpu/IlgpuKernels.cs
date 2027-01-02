using ILGPU;
using ILGPU.Runtime.Cuda;
using System.Runtime.CompilerServices;

namespace TinyAsr.Gpu;

public sealed partial class IlgpuAccelerator
{
    const int Linear = 0, Activate = 1, AddResidual = 2;

    // Avoid contracting a multiply with the next add. Even small differences
    // can flip rounded INT8 codes in the next projection.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float Product(float x, float y)
    {
        if (!CudaAsm.IsSupported) return x * y;
        CudaAsm.Emit("mul.rn.f32 %0, %1, %2;", out float p, x, y);
        return p;
    }

    static int QuantizedByte(float x, float inv)
    {
        float v = Product(x, inv);
        return (int)(v + (v < 0 ? -.5f : .5f)) & 255;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int Pack4(ArrayView<float> x, int start, float inv) =>
        QuantizedByte(x[start], inv) | (QuantizedByte(x[start + 1], inv) << 8) |
        (QuantizedByte(x[start + 2], inv) << 16) | (QuantizedByte(x[start + 3], inv) << 24);

    static void Quantize(Index1D index, ArrayView<float> x, ArrayView<int> codes, ArrayView<float> scales)
    {
        int start = index.X * 64;
        float max = 0;
        for (int j = start; j < start + 64; j += 4)
        {
            float a = MathF.Max(MathF.Abs(x[j]), MathF.Abs(x[j + 1]));
            float b = MathF.Max(MathF.Abs(x[j + 2]), MathF.Abs(x[j + 3]));
            max = MathF.Max(max, MathF.Max(a, b));
        }
        float inv = max == 0 ? 0f : 127f / max;
        scales[index.X] = max / 127f;
        // Anchor the inverse outside the loop. ILGPU O2 otherwise recomputes it for every byte.
        codes[start / 4] = Pack4(x, start, inv);
        for (int j = start + 4; j < start + 64; j += 4)
            codes[j / 4] = Pack4(x, j, inv);
    }

    // One 32-lane warp consumes two contiguous half-groups of 32 values.
    static void QuantizeWarp(ArrayView<float> x, ArrayView<int> codes, ArrayView<float> scales, int count)
    {
        int index = Grid.GlobalIndex.X >> 5;
        if (index >= count) return;
        int lane = Warp.LaneIdx, i = index * 64 + lane;
        float a = x[i], b = x[i + 32];
        float max = MathF.Max(MathF.Abs(a), MathF.Abs(b));
        for (int step = 16; step != 0; step >>= 1)
            max = MathF.Max(max, Warp.ShuffleXor(max, step));
        if (lane == 0) scales[index] = max / 127f;
        float inv = max == 0 ? 0f : 127f / max;
        int pairs = QuantizedByte(a, inv) | (QuantizedByte(b, inv) << 16);
        pairs |= Warp.ShuffleDown(pairs, 1) << 8;
        int next = Warp.ShuffleDown(pairs, 2);
        if ((lane & 3) == 0)
        {
            int dst = index * 16 + (lane >> 2);
            codes[dst] = (pairs & 65535) | (next << 16);
            codes[dst + 8] = (int)((uint)pairs >> 16) | (next & ~65535);
        }
    }

    // Match Encoder.Swoosh's SIMD polynomial before re-quantization.
    static float Swoosh(float value)
    {
        float u = value - 4f;
        float t = MathF.Max(-126f, Product(MathF.Abs(u), -1.44269504f));
        int e = (int)t;
        if (e > t) e--;
        float f = t - e;
        float poly = 1f + Product(f, .6931472f + Product(f, .2402265f + Product(f,
            .05550411f + Product(f, .009618129f + Product(f, .001333355f)))));
        float a = 1f + Product(Interop.IntAsFloat((uint)(e + 127) << 23), poly);
        int bits = (int)Interop.FloatAsInt(a);
        int n = (bits - 0x3f3504f3) >> 23;
        float m = Interop.IntAsFloat((uint)(bits - (n << 23)));
        float s = (m - 1f) / (m + 1f);
        float z = s * s;
        float q = 2f + Product(z, .6666667f + Product(z, .4f + Product(z,
            .2857143f + Product(z, .2222222f + Product(z, .1818182f)))));
        float log = Product(n, .69314718f) + Product(s, q);
        return MathF.Max(u, 0f) + log - Product(value, .08f) - .035f;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int Dot(int x, int w, int acc, bool packed)
    {
        if (CudaAsm.IsSupported && packed)
        {
            CudaAsm.Emit("dp4a.s32.s32 %0, %1, %2, %3;", out int result, x, w, acc);
            return result;
        }
        return acc + ((x << 24) >> 24) * ((w << 24) >> 24) + ((x << 16) >> 24) * ((w << 16) >> 24)
            + ((x << 8) >> 24) * ((w << 8) >> 24) + (x >> 24) * (w >> 24);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int Dot8(ArrayView<int> codes, int x, int w, int acc, bool packed)
    {
        const int high = unchecked((int)0xf0f0f0f0);
        // Signed nibbles become signed bytes scaled by 16, exactly as on the CPU.
        acc = Dot(codes[x], (w << 4) & high, acc, packed);
        return Dot(codes[x + 1], w & high, acc, packed);
    }

    static void Multiply(Index1D index, ArrayView<int> codes, ArrayView<float> inputScale,
        ArrayView<int> weights, ArrayView<float> scales, ArrayView<float> y, int n, int groups,
        ArrayView<float> bias, ArrayView<float> residual, int mode) =>
        Project(index, codes, inputScale, weights, scales, y, n, groups, bias, residual, mode, false);

    static void MultiplyPacked(Index1D index, ArrayView<int> codes, ArrayView<float> inputScale,
        ArrayView<int> weights, ArrayView<float> scales, ArrayView<float> y, int n, int groups,
        ArrayView<float> bias, ArrayView<float> residual, int mode) =>
        Project(index, codes, inputScale, weights, scales, y, n, groups, bias, residual, mode, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Project(Index1D index, ArrayView<int> codes, ArrayView<float> inputScale,
        ArrayView<int> weights, ArrayView<float> scales, ArrayView<float> y, int n, int groups,
        ArrayView<float> bias, ArrayView<float> residual, int mode, bool packed)
    {
        int row = (int)((uint)index.X / (uint)n), col = index.X - row * n;
        float sum = 0;
        for (int g = 0; g < groups; g++)
        {
            int x = (row * groups + g) * 16;
            int w = g * 8 * n + col;
            // Unroll one group so the compiler can schedule independent loads together.
            int dot = Dot8(codes, x, weights[w], 0, packed);
            dot = Dot8(codes, x + 2, weights[w + n], dot, packed);
            dot = Dot8(codes, x + 4, weights[w + 2 * n], dot, packed);
            dot = Dot8(codes, x + 6, weights[w + 3 * n], dot, packed);
            dot = Dot8(codes, x + 8, weights[w + 4 * n], dot, packed);
            dot = Dot8(codes, x + 10, weights[w + 5 * n], dot, packed);
            dot = Dot8(codes, x + 12, weights[w + 6 * n], dot, packed);
            dot = Dot8(codes, x + 14, weights[w + 7 * n], dot, packed);
            sum += Product(dot, inputScale[row * groups + g] * scales[g * n + col]);
        }
        if (bias.Length > 0) sum += bias[col];
        if (mode == Activate) sum = Swoosh(sum);
        if (mode == AddResidual) sum = residual[index.X] + sum;
        y[index.X] = sum;
    }
}
