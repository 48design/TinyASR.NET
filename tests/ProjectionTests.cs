using System.Runtime.Intrinsics.X86;
using TinyAsr;

internal static class ProjectionTests
{
    internal static void Run()
    {
        var random = new Random(0x731);
        foreach (int k in new[] { 16, 72, 128, 288, 512 })
        foreach (int m in new[] { 1, 5, 6, 8, 13 })
        {
            const int n = 32;
            bool convolution = k is 72 or 288;
            var bytes = new byte[n * k];
            random.NextBytes(bytes);
            Array.Fill(bytes, (byte)128, 0, k);
            var x = new float[m * k];
            var bias = new float[n];
            var scales = new float[n];
            for (int i = 0; i < x.Length; i++) x[i] = random.NextSingle() * 2 - 1;
            if (m > 1) x.AsSpan(k, k).Clear();
            x.AsSpan(0, k).Fill(-1f);
            for (int i = 0; i < n; i++)
            {
                bias[i] = random.NextSingle();
                scales[i] = random.NextSingle() * .02f;
            }
            var y = new float[m * n];
            new Int8Projection(bytes, scales, k, convolution).Run(x, y, bias);
            for (int i = 0; i < m; i++)
            {
                float max = 0;
                for (int p = 0; p < k; p++) max = Math.Max(max, Math.Abs(x[i * k + p]));
                float inv = max == 0 ? 0 : 127 / max;
                for (int j = 0; j < n; j++)
                {
                    int dot = 0;
                    for (int p = 0; p < k; p++)
                    {
                        int index = convolution ? p % (k / 9) * 9 + p / (k / 9) : p;
                        float f = x[i * k + p] * inv;
                        dot += (sbyte)bytes[j * k + index] * (int)(f + MathF.CopySign(.5f, f));
                    }
                    float expected = dot * (scales[j] * (max / 127)) + bias[j];
                    if (expected != y[i * n + j]) throw new Exception($"INT8 mismatch at {m}x{n}x{k}");
                }
            }
            if (!FloatPanels.IsSupported) continue;
            float[] matrix = Array.ConvertAll(bytes, b => (float)(sbyte)b);
            new FloatPanels(matrix, n, k).Run(x, y, bias, -1);
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    float expected = bias[j];
                    for (int p = 0; p < k; p++)
                        expected = MathF.FusedMultiplyAdd(matrix[j * k + p], x[i * k + p], expected);
                    if (expected != y[i * n + j]) throw new Exception("Float panel mismatch");
                }
        }
        if (FloatPanels.IsSupported)
        {
            CheckMaskedPanels(random);
            Console.WriteLine(Avx512F.IsSupported ? "AVX-512 float panels passed." : "AVX2 FMA float panels passed.");
        }
        Console.WriteLine("Projection products match scalar references.");
    }

    static void CheckMaskedPanels(Random random)
    {
        const int n = 32 + 2 * 1024, k = 9;
        var weights = new float[n * k];
        for (int i = 0; i < weights.Length; i++) weights[i] = random.NextSingle() - .5f;
        var panels = new FloatPanels(weights, n, k);
        foreach (int m in new[] { 1, 2, 3, 4, 7, 11 })
        {
            var x = new float[m * k + 2];
            var y = new float[m * n + 2];
            for (int i = 0; i < x.Length; i++) x[i] = random.NextSingle() - .5f;
            Array.Fill(y, float.NaN);
            panels.Run(x.AsSpan(1, m * k), y.AsSpan(1, m * n), null, 1);
            if (!float.IsNaN(y[0]) || !float.IsNaN(y[^1])) throw new Exception("Float output guard overwritten.");
            for (int r = 0; r < m; r++)
                for (int j = 0; j < n; j++)
                {
                    float value = 0;
                    for (int p = 0; p < k; p++)
                        value = MathF.FusedMultiplyAdd(x[1 + r * k + p], weights[j * k + p], value);
                    if (j is >= 32 and < 1056) value = float.NegativeInfinity;
                    if (y[1 + r * n + j] != value) throw new Exception("Float panel language mask mismatch.");
                }
        }
    }
}
