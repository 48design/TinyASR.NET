using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr;

// The smaller attention projections have a partial INT4 group. Like upstream,
// keep their activations in float and interleave adjacent output channels.
internal sealed class FloatPanels
{
    readonly int n, k;
    readonly float[] panel;

    internal static bool IsSupported => Avx512F.IsSupported || (Avx2.IsSupported && Fma.IsSupported);

    internal FloatPanels(float[] matrix, int rows, int cols, bool prepacked = false)
    {
        if (rows <= 0 || rows % 16 != 0 || cols <= 0 || (long)rows * cols != matrix.Length)
            throw new InvalidDataException("Invalid float panel dimensions.");
        n = rows;
        k = cols;
        if (prepacked) { panel = matrix; return; }
        panel = new float[matrix.Length];
        for (int j = 0; j < n; j++)
            for (int p = 0; p < k; p++)
                panel[(j & ~15) * k + p * 16 + j % 16] = matrix[j * k + p];
    }

    internal void WritePacked(Stream stream) =>
        stream.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(panel.AsSpan()));

    internal void Run(Span<float> input, Span<float> output, float[]? bias, int language)
    {
        int m = input.Length / k;
        if (input.Length % k != 0 || output.Length != (long)m * n || bias != null && bias.Length < n)
            throw new InvalidDataException("Invalid float projection buffers.");
        if (!Avx512F.IsSupported)
        {
            Run256(input, output, bias, language);
            return;
        }
        for (int j = 0; j < n; j += 16)
        {
            if (language >= 0 && j >= 32 && (j - 32) / 1024 != language)
            {
                for (int r = 0; r < m; r++) output.Slice(r * n + j, 16).Fill(float.NegativeInfinity);
                continue;
            }
            var b = bias is null ? Vector512<float>.Zero : Vector512.LoadUnsafe(ref bias[j]);
            int i = 0;
            for (; i <= m - 8; i += 8)
            {
                var a0 = b; var a1 = b; var a2 = b; var a3 = b;
                var a4 = b; var a5 = b; var a6 = b; var a7 = b;
                ref float r0 = ref input[i * k];
                ref float r1 = ref Unsafe.Add(ref r0, k);
                ref float r2 = ref Unsafe.Add(ref r1, k);
                ref float r3 = ref Unsafe.Add(ref r2, k);
                ref float r4 = ref Unsafe.Add(ref r3, k);
                ref float r5 = ref Unsafe.Add(ref r4, k);
                ref float r6 = ref Unsafe.Add(ref r5, k);
                ref float r7 = ref Unsafe.Add(ref r6, k);
                ref float w = ref panel[j * k];
                for (nuint p = 0; p < (nuint)k; p++)
                {
                    var v = Vector512.LoadUnsafe(ref w, p * 16);
                    a0 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r0, p)), a0);
                    a1 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r1, p)), a1);
                    a2 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r2, p)), a2);
                    a3 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r3, p)), a3);
                    a4 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r4, p)), a4);
                    a5 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r5, p)), a5);
                    a6 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r6, p)), a6);
                    a7 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r7, p)), a7);
                }
                int o = i * n + j;
                a0.StoreUnsafe(ref output[o]); a1.StoreUnsafe(ref output[o + n]);
                a2.StoreUnsafe(ref output[o + 2 * n]); a3.StoreUnsafe(ref output[o + 3 * n]);
                a4.StoreUnsafe(ref output[o + 4 * n]); a5.StoreUnsafe(ref output[o + 5 * n]);
                a6.StoreUnsafe(ref output[o + 6 * n]); a7.StoreUnsafe(ref output[o + 7 * n]);
            }
            // The common beam width reuses a weight vector across four hypotheses.
            if (i <= m - 4)
            {
                var a0 = b; var a1 = b; var a2 = b; var a3 = b;
                ref float r0 = ref input[i * k];
                ref float r1 = ref Unsafe.Add(ref r0, k);
                ref float r2 = ref Unsafe.Add(ref r1, k);
                ref float r3 = ref Unsafe.Add(ref r2, k);
                ref float w = ref panel[j * k];
                for (nuint p = 0; p < (nuint)k; p++)
                {
                    var v = Vector512.LoadUnsafe(ref w, p * 16);
                    a0 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r0, p)), a0);
                    a1 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r1, p)), a1);
                    a2 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r2, p)), a2);
                    a3 = Avx512F.FusedMultiplyAdd(v, Vector512.Create(Unsafe.Add(ref r3, p)), a3);
                }
                int o = i * n + j;
                a0.StoreUnsafe(ref output[o]); a1.StoreUnsafe(ref output[o + n]);
                a2.StoreUnsafe(ref output[o + 2 * n]); a3.StoreUnsafe(ref output[o + 3 * n]);
                i += 4;
            }
            for (; i < m; i++)
            {
                ref float row = ref input[i * k];
                ref float w = ref panel[j * k];
                var a = b;
                for (nuint p = 0; p < (nuint)k; p++)
                    a = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref w, p * 16), Vector512.Create(Unsafe.Add(ref row, p)), a);
                a.StoreUnsafe(ref output[i * n + j]);
            }
        }
    }

    // Reuse the same 16-column layout. Eight accumulators fit the AVX2
    // register file and preserve the AVX-512 FMA order in each lane.
    private void Run256(Span<float> input, Span<float> output, float[]? bias, int language)
    {
        int m = input.Length / k;
        for (int j = 0; j < n; j += 16)
        {
            if (language >= 0 && j >= 32 && (j - 32) / 1024 != language)
            {
                for (int r = 0; r < m; r++) output.Slice(r * n + j, 16).Fill(float.NegativeInfinity);
                continue;
            }

            var low = bias is null ? default : Vector256.LoadUnsafe(ref bias[j]);
            var high = bias is null ? default : Vector256.LoadUnsafe(ref bias[j + 8]);
            ref float w = ref panel[j * k];
            int i = 0;
            for (; i <= m - 4; i += 4)
            {
                var a0 = low; var a1 = high;
                var b0 = low; var b1 = high;
                var c0 = low; var c1 = high;
                var d0 = low; var d1 = high;
                ref float r0 = ref input[i * k];
                ref float r1 = ref Unsafe.Add(ref r0, k);
                ref float r2 = ref Unsafe.Add(ref r1, k);
                ref float r3 = ref Unsafe.Add(ref r2, k);
                for (nuint p = 0; p < (nuint)k; p++)
                {
                    var lo = Vector256.LoadUnsafe(ref w, p * 16);
                    var hi = Vector256.LoadUnsafe(ref w, p * 16 + 8);
                    var x = Vector256.Create(Unsafe.Add(ref r0, p));
                    a0 = Fma.MultiplyAdd(lo, x, a0);
                    a1 = Fma.MultiplyAdd(hi, x, a1);
                    x = Vector256.Create(Unsafe.Add(ref r1, p));
                    b0 = Fma.MultiplyAdd(lo, x, b0);
                    b1 = Fma.MultiplyAdd(hi, x, b1);
                    x = Vector256.Create(Unsafe.Add(ref r2, p));
                    c0 = Fma.MultiplyAdd(lo, x, c0);
                    c1 = Fma.MultiplyAdd(hi, x, c1);
                    x = Vector256.Create(Unsafe.Add(ref r3, p));
                    d0 = Fma.MultiplyAdd(lo, x, d0);
                    d1 = Fma.MultiplyAdd(hi, x, d1);
                }
                int o = i * n + j;
                a0.StoreUnsafe(ref output[o]); a1.StoreUnsafe(ref output[o + 8]);
                b0.StoreUnsafe(ref output[o + n]); b1.StoreUnsafe(ref output[o + n + 8]);
                c0.StoreUnsafe(ref output[o + n * 2]); c1.StoreUnsafe(ref output[o + n * 2 + 8]);
                d0.StoreUnsafe(ref output[o + n * 3]); d1.StoreUnsafe(ref output[o + n * 3 + 8]);
            }
            for (; i < m; i++)
            {
                ref float row = ref input[i * k];
                var a0 = low; var a1 = high;
                for (nuint p = 0; p < (nuint)k; p++)
                {
                    var x = Vector256.Create(Unsafe.Add(ref row, p));
                    a0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, p * 16), x, a0);
                    a1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, p * 16 + 8), x, a1);
                }
                a0.StoreUnsafe(ref output[i * n + j]);
                a1.StoreUnsafe(ref output[i * n + j + 8]);
            }
        }
    }
}
