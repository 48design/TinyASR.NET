using TinyAsr.Audio;
using System.Runtime.InteropServices;
using TinyAsr.Int4;

if (args is ["--trace-blocks", var cache]) { DeviceBlockTests.Trace(cache); return; }
if (args is ["--trace-blocks", var folder, "live" or "fast"]) { DeviceBlockTests.Trace(folder, args[2]); return; }
if (args is ["--check-blocks", var dir, "live" or "fast"]) { DeviceBlockTests.Trace(dir, args[2], fixedClock: true); return; }
CheckValidation();
CheckAudio();
ProjectionTests.Run();
ContextTests.Run();
WritingTests.Run();
if(args.Length>0) SpeechTests.Run(args);
foreach (var kernel in Enum.GetValues<Kernel>())
{
    try
    {
        using var probe = new Int4Matrix(1, 16, 16, new sbyte[16], [1f], kernel);
        if (probe.Kernel == Kernel.Auto || (kernel != Kernel.Auto && kernel != probe.Kernel))
            throw new Exception($"Unexpected dispatch {kernel} -> {probe.Kernel}");
    }
    catch (PlatformNotSupportedException) when (kernel is not (Kernel.Auto or Kernel.Scalar))
    {
        Console.WriteLine($"{kernel}: unsupported, skipped");
        continue;
    }

    var rng = new Random(0x54a5);
    int calls = 0;
    foreach (var (m, n, k, g) in new (int, int, int, int)[]
    {
        (1, 1, 16, 16), (2, 7, 32, 16), (3, 9, 160, 80), (4, 8, 64, 64),
        (5, 19, 128, 64), (6, 16, 48, 48), (7, 21, 192, 96), (8, 32, 512, 512),
        (17, 70, 1152, 1152), (31, 15, 128, 32), (32, 33, 256, 64),
        (33, 40, 512, 64), (65, 17, 128, 128), (2, 3, 65536, 65536)
    })
        calls += CheckProduct(kernel, rng, m, n, k, g);
    for (int i = 0; i < 32; i++)
    {
        int group = 16 * rng.Next(1, 9);
        calls += CheckProduct(kernel, rng, rng.Next(1, 40), rng.Next(1, 51), group * rng.Next(1, 6), group);
    }
    CheckAllocations(kernel);
    Console.WriteLine($"{kernel}: {calls} exact products, zero managed bytes in 1,000 warm calls");
}

static int CheckProduct(Kernel kernel, Random rng, int m, int n, int k, int g)
{
    var codes = new sbyte[n * k];
    for (int i = 0; i < codes.Length; i++)
        codes[i] = i < k ? (sbyte)-8 : i < 2 * k ? (sbyte)7 : (sbyte)rng.Next(-8, 8);
    var scales = new float[n * (k / g)];
    for (int i = 0; i < scales.Length; i++)
        scales[i] = (i % 23 == 22) ? 0f : rng.NextSingle() * .05f + .01f;
    var bias = new float[n];
    for (int j = 0; j < n; j++) bias[j] = rng.NextSingle() * 2 - 1;

    using var matrix = new Int4Matrix(n, k, g, codes, scales, kernel);
    using var workspace = new Int4Workspace(k, g);
    var inputs = new float[m * k + 1];
    var outputs = new float[m * n + 34];
    ReadOnlySpan<float> edges = [127, -0f, .5f, -.5f, 1.5f, -1.5f, 2.5f, -2.5f,
                                126.5f, -126.5f, .49999997f, -.49999997f, 3, -127, 0, 64.5f];
    for (int pass = 0; pass < 4; pass++)
    {
        int rows = pass == 1 ? 1 : m;
        var input = inputs.AsSpan(1, rows * k);
        ReadOnlySpan<float> b = pass is 0 or 3 ? bias : [];
        for (int i = 0; i < input.Length; i++)
            input[i] = pass switch
            {
                0 => (rng.NextSingle() * 2 - 1) * (1 + i / g % 13),
                1 => 0,
                2 => edges[i % edges.Length],
                _ => i / g % 2 == 0 ? 127f : -127f
            };
        Array.Fill(outputs, float.PositiveInfinity);
        var actual = outputs.AsSpan(17, rows * n);
        matrix.Multiply(input, b, actual, workspace);
        if (outputs.AsSpan(0, 17).ContainsAnyExcept(float.PositiveInfinity) ||
            outputs.AsSpan(17 + actual.Length).ContainsAnyExcept(float.PositiveInfinity))
            throw new Exception($"Output guard overwritten: {kernel} {rows}x{n}x{k} g{g}");

        for (int r = 0; r < rows; r++)
        for (int j = 0; j < n; j++)
        {
            float expected = Reference(input.Slice(r * k, k), codes.AsSpan(j * k, k),
                scales.AsSpan(j * (k / g), k / g), g, b.IsEmpty ? 0f : b[j]);
            float value = actual[r * n + j];
            if (BitConverter.SingleToInt32Bits(expected) != BitConverter.SingleToInt32Bits(value))
                throw new Exception($"{kernel} {rows}x{n}x{k} g{g} pass {pass} [{r},{j}]: expected {expected:R}, got {value:R}");
        }
    }
    return 4;
}

// Evaluate one output directly from signed codes without panel packing or zero-point correction.
static float Reference(ReadOnlySpan<float> row, ReadOnlySpan<sbyte> weights,
    ReadOnlySpan<float> scales, int group, float bias)
{
    float result = 0;
    for (int c = 0; c < scales.Length; c++)
    {
        int start = c * group;
        float max = 0;
        for (int i = start; i < start + group; i++) max = MathF.Max(max, MathF.Abs(row[i]));
        float inv = max == 0 ? 0 : 127f / max;
        int dot = 0;
        for (int i = start; i < start + group; i++)
        {
            float x = row[i] * inv;
            dot += (int)(x + MathF.CopySign(.5f, x)) * weights[i];
        }
        result += (dot * 16) * ((max / 127f) * (scales[c] / 16f));
    }
    return result + bias;
}

static void CheckAllocations(Kernel kernel)
{
    const int m = 7, n = 19, k = 128, g = 64;
    float[] input = new float[m * k], output = new float[m * n], bias = new float[n];
    Array.Fill(input, 1f);
    using var matrix = new Int4Matrix(n, k, g, new sbyte[n * k], new float[n * (k / g)], kernel);
    using var workspace = new Int4Workspace(k, g);
    for (int i = 0; i < 100; i++) matrix.Multiply(input, bias, output, workspace);
    long before = GC.GetAllocatedBytesForCurrentThread();
    for (int i = 0; i < 1000; i++) matrix.Multiply(input, bias, output, workspace);
    long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
    if (allocated != 0) throw new Exception($"{kernel} allocated {allocated} bytes");
}

static void CheckValidation()
{
    static void Expect<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new Exception($"Expected {typeof(T).Name}");
    }
    static void Reject(Action action) => Expect<ArgumentException>(action);

    sbyte[] codes = new sbyte[32];
    Reject(() => new Int4Workspace(0, 16).Dispose());
    Reject(() => new Int4Workspace(32, 48).Dispose());
    Reject(() => new Int4Workspace(65552, 65552).Dispose());
    Reject(() => new Int4Matrix(1, 32, 16, codes, [1, 1], (Kernel)999).Dispose());
    Reject(() => new Int4Matrix(0, 32, 16, [], []).Dispose());
    Reject(() => new Int4Matrix(1, 32, 0, codes, []).Dispose());
    Reject(() => new Int4Matrix(1, 32, 8, codes, new float[4]).Dispose());
    Reject(() => new Int4Matrix(1, 32, 16, codes[..31], [1, 1]).Dispose());
    Reject(() => new Int4Matrix(1, 32, 16, codes, [1]).Dispose());
    foreach (sbyte invalid in new sbyte[] { -9, 8 })
    {
        codes[^1] = invalid;
        Reject(() => new Int4Matrix(1, 32, 16, codes, [1, 1]).Dispose());
    }
    codes[^1] = 0;
    using var matrix = new Int4Matrix(1, 32, 16, codes, [1, 1]);
    using var scratch = new Int4Workspace(32, 16);
    using var other = new Int4Workspace(32, 32);
    float[] input = new float[32], output = new float[1];
    Reject(() => matrix.Multiply([], [], [], scratch));
    Reject(() => matrix.Multiply(input[..31], [], output, scratch));
    Reject(() => matrix.Multiply(input, [1, 2], output, scratch));
    Reject(() => matrix.Multiply(input, [], new float[2], scratch));
    Reject(() => matrix.Multiply(input, [], output, other));
    Reject(() => matrix.Multiply(input, [], input.AsSpan(31), scratch));
    Reject(() => matrix.Multiply(input, output, output, scratch));
    using var retired = new Int4Workspace(32, 16);
    retired.Dispose();
    Expect<ObjectDisposedException>(() => matrix.Multiply(input, [], output, retired));
    matrix.Dispose();
    Expect<ObjectDisposedException>(() => matrix.Multiply(input, [], output, scratch));
}

static void CheckAudio()
{
    var model = new LogMel();
    var expected = MemoryMarshal.Cast<byte,float>(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "mel.bin")).AsSpan());
    Span<float> output = stackalloc float[80];
    int count = 0;
    float error = 0;
    foreach (int n in new[] { 80, 279, 280, 1600, 2049 })
    {
        float[] x = new float[n];
        for (int i = 0; i < n; i++) x[i] = ((i * 197 + i * i * 7) % 2048 - 1024) / 1024f;
        for (int i = 0; i < LogMel.FrameCount(n); i++)
        {
            model.Frame(x, i, output);
            foreach (float f in output) error = Math.Max(error, Math.Abs(f - expected[count++]));
        }
    }
    if (count != expected.Length || !(error <= 1e-4f) || LogMel.FrameCount(279,false) != 0 ||
        LogMel.FrameCount(280,false) != 1) throw new Exception($"Filterbank mismatch {error}");
    Console.WriteLine($"{count} log-mel values verified against TinyASR, max error {error}");
}
