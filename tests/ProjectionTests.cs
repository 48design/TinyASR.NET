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
            if (!Avx512F.IsSupported) continue;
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
        Console.WriteLine("Projection products match scalar references.");
    }
}
