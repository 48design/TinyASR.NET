using TinyAsr.Int4;

namespace TinyAsr.Gpu;

internal static class DeviceChecks
{
    internal static int Verify(IInt4Accelerator backend)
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
        return checks;
    }

    internal static int VerifyBlocks(IlgpuAccelerator device)
    {
        var random = new Random(58);
        float[] Values(int size) => Array.ConvertAll(new float[size], _ => 2 * random.NextSingle() - 1);
        Int4Matrix Matrix(int n, int k, out IDeviceMatrix handle)
        {
            var codes = Array.ConvertAll(new sbyte[n * k], _ => (sbyte)random.Next(-8, 8));
            var scales = Array.ConvertAll(new float[n * k / 64], _ => random.NextSingle() * .04f);
            handle = device.Upload(n, k, 64, codes, scales);
            return new(n, k, 64, codes, scales, Kernel.Scalar);
        }

        int checks = 0;
        foreach ((int width, int hidden) in new[] { (64, 192), (128, 64), (128, 512) })
        {
            using var a = Matrix(hidden, width, out var first);
            using var b = Matrix(width, hidden, out var second);
            using var releaseA = first;
            using var releaseB = second;
            using var w1 = new Int4Workspace(width, 64);
            using var w2 = new Int4Workspace(hidden, 64);
            float[] biasA = Values(hidden), biasB = Values(width);
            foreach (int rows in new[] { 1, 13, 3, 1 })
            {
                float[] x = Values(rows * width), tmp = new float[rows * hidden];
                float[] expected = new float[x.Length], result = new float[x.Length];
                if (rows == 1) x.AsSpan().Clear();
                else x.AsSpan(0, 64).Clear();
                // Quantization ties and signs across both halves of a group.
                if (rows == 3)
                    for (int i = 64; i < 128; i++) x[i] = i == 64 ? 127f : i - 95.5f;
                biasA[0] += .5f;
                biasB[^1] -= .25f;
                float[] ba = rows == 3 ? [] : biasA, bb = rows == 3 ? [] : biasB;
                a.Multiply(x, ba, tmp, w1);
                Encoder.Swoosh(tmp);
                b.Multiply(tmp, bb, expected, w2);
                device.FeedForward(first, second, x, ba, bb, result);
                device.ResetProfile();
                result.AsSpan().Fill(float.NaN);
                device.FeedForward(first, second, x, ba, bb, result);
                var p = device.GetProfile();
                if (p.Allocations != 0 || p.ProjectionCalls != 2 || p.FeedForwardCalls != 1 ||
                    p.UploadCalls != 1 || p.DownloadCalls != 1 || p.UploadBytes != x.Length * 4 ||
                    p.DownloadBytes != p.UploadBytes || p.KernelLaunches != 4 || p.Shapes.Length != (p.Profiling ? 2 : 0))
                    throw new Exception($"Block accounting or buffer reuse failed: {p}");
                for (int i = 0; i < x.Length; i++)
                {
                    float value = x[i] + expected[i];
                    if (!float.IsFinite(result[i]) || MathF.Abs(value - result[i]) > 1e-5f * (1f + MathF.Abs(value)))
                        throw new Exception($"Block mismatch {rows} × {width} × {hidden} at {i}: {result[i]} vs {value}");
                    checks++;
                }
            }
            var input = Values(width);
            try { device.FeedForward(first, second, input, [], [], input); throw new Exception("Aliasing accepted"); }
            catch (ArgumentException) { }
            second.Dispose();
            try { device.FeedForward(first, second, input, [], [], new float[width]); throw new Exception("Released matrix accepted"); }
            catch (ObjectDisposedException) { }
        }
        var profile = device.GetProfile();
        if (profile.WeightBytes != 0 || profile.BiasBytes != 0) throw new Exception("Matrix memory leak");
        return checks;
    }
}
