using TinyAsr;
using TinyAsr.Gpu;
using TinyAsr.Int4;

using var simulator = IlgpuAccelerator.Simulate();
Verify(simulator);
using var cuda = IlgpuAccelerator.TryCreateCuda(out var error);
if (cuda != null) Verify(cuda);
else Console.WriteLine($"CUDA unavailable, CPU fallback selected. {error}");

static void Verify(IInt4Accelerator backend)
{
    var random = new Random(11);
    int checks = 0;
    foreach (int k in new[] {64, 128, 512})
    foreach (int n in new[] {7, 64})
    {
        sbyte[] codes = new sbyte[n * k];
        float[] scales = new float[n * (k / 64)], bias = new float[n];
        for (int i = 0; i < codes.Length; i++) codes[i] = (sbyte)(random.Next(16) - 8);
        for (int i = 0; i < scales.Length; i++) scales[i] = random.NextSingle() * .1f;
        for (int i = 0; i < bias.Length; i++) bias[i] = random.NextSingle() - .5f;
        using var cpu = new Int4Matrix(n, k, 64, codes, scales, Kernel.Scalar);
        using var workspace = new Int4Workspace(k, 64);
        using var matrix = backend.Upload(n, k, 64, codes, scales);
        foreach (int rows in new[] {1, 13, 3})
        {
            float[] x = new float[k * rows], expected = new float[n * rows], actual = new float[n * rows];
            for (int i = 0; i < x.Length; i++) x[i] = 2f * random.NextSingle() - 1f;
            if (rows > 1) x.AsSpan(k, k).Clear();
            var b = rows > 1 ? bias : Array.Empty<float>();
            cpu.Multiply(x, b, expected, workspace);
            matrix.Multiply(x, b, actual);
            for (int j = 0; j < actual.Length; j++)
            {
                if (!float.IsFinite(actual[j]) || MathF.Abs(expected[j] - actual[j]) > 1e-5f * (1f + MathF.Abs(expected[j])))
                    throw new Exception($"Projection mismatch at {j} with {rows} × {n} × {k}");
                checks++;
            }
        }
    }
    Console.WriteLine($"{backend.Name} passed {checks} projection values.");
}
