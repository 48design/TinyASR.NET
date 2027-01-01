using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using TinyAsr.Int4;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length == 0 || args.Contains("--help"))
{
    Console.WriteLine("Bench --rust <tinyref> [--isa auto|avx512|avxvnni|avx2|scalar] [--case M,N,K,G] [--model fr-de.tzf.gz] [--pairs 15] [--ms 35] [--quick] [--csv samples.csv] [--verify]");
    return;
}

string? rust = null, csvPath = null, modelPath = null;
var kernel = Kernel.Auto;
var pairs = args.Contains("--quick") ? 5 : 15;
var ms = args.Contains("--quick") ? 8 : 35;
var verify = args.Contains("--verify");
int[]? single = null;
for (var i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--rust": rust = Path.GetFullPath(args[++i]); break;
        case "--model": modelPath = args[++i]; break;
        case "--isa": kernel = Enum.Parse<Kernel>(args[++i], true); break;
        case "--case": single = Array.ConvertAll(args[++i].Split(','), int.Parse); break;
        case "--pairs": pairs = int.Parse(args[++i]); break;
        case "--ms": ms = int.Parse(args[++i]); break;
        case "--csv": csvPath = args[++i]; break;
        case "--verify" or "--quick": break;
        default: throw new ArgumentException($"Unknown argument {args[i]}");
    }
}
if (!File.Exists(rust)) throw new ArgumentException("Pass --rust with the path to tinyref.");
if (pairs < 1 || ms < 1) throw new ArgumentException("Expected positive --pairs and --ms.");
if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("The binary fixtures are little endian.");

// The first eight sizes occur in the fr-de.tzf encoder. Activations and bias remain synthetic.
(int M, int N, int K, int G)[] suite = [
    (1, 512, 512, 64), (4, 1152, 512, 64), (4, 512, 1152, 64), (8, 768, 384, 64),
    (8, 384, 1024, 64), (16, 576, 256, 64), (32, 272, 192, 64), (64, 384, 384, 64),
    (1, 1024, 1024, 128), (5, 259, 256, 32), (17, 513, 512, 64), (32, 512, 1024, 128)
];
var model = modelPath is null ? null : new EncoderWeights(modelPath);
if (model != null) suite = suite[..8];
else if (verify) suite = [..suite, (1,1,16,16), (5,19,128,64), (33,40,512,64), (2,7,32,16),
    (17,70,1152,1152), (2,16,48,48), (3,9,160,80), (7,21,192,96), (2,11,64,32)];
if (single is [var rows, var columns, var width, var group]) suite = [(rows, columns, width, group)];
else if (single != null) throw new ArgumentException("Expected --case M,N,K,G.");
using var csv = csvPath == null || verify ? null : new StreamWriter(csvPath);
csv?.WriteLine("m,n,k,group,weights,csharp_isa,rust_isa,pair,first,repeats,csharp_ns,rust_ns,managed_bytes");
var temp = Directory.CreateTempSubdirectory("tiny-int4-");
try
{
    var inputPath = Path.Combine(temp.FullName, "input.bin");
    var outputPath = Path.Combine(temp.FullName, "output.bin");
    var logSum = 0d;
    long checkedValues = 0;
    Console.WriteLine($".NET {Environment.Version} {RuntimeInformation.ProcessArchitecture} | {suite.Length} shapes | single-thread | {(model == null ? "synthetic" : "fr-de.tzf")} weights");
    if (!verify) Console.WriteLine($"M,N,K,G            C# / Rust ISA         C# us    Rust us    Paired speedup [Q1, Q3]  ({pairs} pairs)");
    foreach (var (m, n, k, g) in suite)
    {
        if (m <= 0 || n <= 0 || k <= 0 || g <= 0 || g % 16 != 0 || k % g != 0)
            throw new ArgumentException("M,N,K,G must be positive, G a multiple of 16 and K divisible by G.");
        var shape = $"{m},{n},{k},{g}";
        var random = new Random(47291);
        var input = new float[checked(m * k)];
        var codes = new sbyte[checked(n * k)];
        var scales = new float[codes.Length / g];
        var bias = new float[n];
        var output = new float[checked(m * n)];
        foreach (ref var a in input.AsSpan()) a = random.NextSingle() * 6 - 3;
        foreach (ref var b in codes.AsSpan()) b = (sbyte)random.Next(-8, 8);
        foreach (ref var s in scales.AsSpan()) s = random.NextSingle() * 0.05f + 0.01f;
        foreach (ref var b in bias.AsSpan()) b = random.NextSingle() * 2 - 1;
        var weights = model?.Fill(n, k, g, codes, scales) ?? "synthetic";
        if (verify)
        {
            ReadOnlySpan<float> ties = [127, -0f, .5f, -.5f, 1.5f, -1.5f, 2.5f, -2.5f, 126.5f, -126.5f, 0, -127];
            ties.CopyTo(input);
            if (input.Length / g >= 2) Array.Clear(input, g, g);
        }
        using (var file = File.Create(inputPath))
        {
            ReadOnlySpan<int> header = [m, n, k, g];
            file.Write(MemoryMarshal.AsBytes(header));
            file.Write(MemoryMarshal.AsBytes(input.AsSpan()));
            file.Write(MemoryMarshal.AsBytes(codes.AsSpan()));
            file.Write(MemoryMarshal.AsBytes(scales.AsSpan()));
            file.Write(MemoryMarshal.AsBytes(bias.AsSpan()));
        }
        File.Delete(outputPath);
        using var matrix = new Int4Matrix(n, k, g, codes, scales, kernel);
        using var scratch = new Int4Workspace(k, g);
        var start = new ProcessStartInfo(rust)
        {
            UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            ArgumentList = { inputPath, outputPath, "0" }
        };
        start.Environment.Remove("TINYASR_INT8");
        start.Environment.Remove("TINYASR_KERNEL");
        start.Environment.Remove("INT8_DOT");
        start.Environment.Remove("TINYASR_X86");
        start.Environment.Remove("TINYASR_INT_X86");
        if (kernel == Kernel.Avx2)
            start.Environment["TINYASR_X86"] = start.Environment["TINYASR_INT_X86"] = "avx2";
        using var process = Process.Start(start)!;
        if (process.StandardOutput.ReadLine() != "READY") throw new InvalidOperationException(process.StandardError.ReadToEnd());
        var dispatch = process.StandardError.ReadLine();
        if ((kernel == Kernel.Avx2 && dispatch != "Avx2") || (kernel == Kernel.Avx512 && dispatch != "Avx512Vnni"))
            throw new InvalidOperationException($"Unexpected Rust dispatch {dispatch} for {kernel}.");
        var expected = File.ReadAllBytes(outputPath);
        void Check()
        {
            if (expected.Length != output.Length * sizeof(float)) throw new InvalidDataException("Invalid reference output length.");
            var reference = MemoryMarshal.Cast<byte, float>(expected);
            for (var j = 0; j < output.Length; j++)
                if (!float.IsFinite(output[j]) || BitConverter.SingleToInt32Bits(reference[j]) != BitConverter.SingleToInt32Bits(output[j]))
                    throw new InvalidOperationException($"{shape} [{j}] Rust {reference[j]:R} vs C# {output[j]:R}.");
        }
        long Rust(int count)
        {
            process.StandardInput.WriteLine(count);
            var ns = process.StandardOutput.ReadLine();
            if (!long.TryParse(ns, out var elapsed) || elapsed <= 0) throw new InvalidOperationException($"Rust timer failed. {ns}");
            return elapsed;
        }
        long Managed(int count)
        {
            var before = GC.GetAllocatedBytesForCurrentThread();
            var stamp = Stopwatch.GetTimestamp();
            for (var j = 0; j < count; j++) matrix.Multiply(input, bias, output, scratch);
            var ticks = Stopwatch.GetTimestamp() - stamp;
            var bytes = GC.GetAllocatedBytesForCurrentThread() - before;
            if (bytes != 0) throw new InvalidOperationException($"{shape} allocated {bytes} managed bytes in {count} calls.");
            return (long)(ticks * (1e9 / Stopwatch.Frequency));
        }

        for (var j = 0; j < 3; j++) matrix.Multiply(input, bias, output, scratch);
        Check();
        _ = Stopwatch.GetTimestamp();
        Managed(3);
        Check();
        checkedValues += output.Length;
        var isa = $"{matrix.Kernel}/{dispatch}";
        if (!verify)
        {
            int repeats = 1;
            long longest;
            while ((longest = Math.Max(Managed(repeats), Rust(repeats))) < 3_000_000) repeats *= 2;
            repeats = Math.Max(1, (int)Math.Round(ms * 1e6 * repeats / longest));
            var csTimes = new double[pairs];
            var rustTimes = new double[pairs];
            var ratios = new double[pairs];
            for (var pair = 0; pair < pairs; pair++)
            {
                bool csFirst = pair % 2 == 0;
                long cs, rs;
                if (csFirst) { cs = Managed(repeats); rs = Rust(repeats); }
                else { rs = Rust(repeats); cs = Managed(repeats); }
                csTimes[pair] = cs / (repeats * 1000d);
                rustTimes[pair] = rs / (repeats * 1000d);
                ratios[pair] = (double)rs / cs;
                csv?.WriteLine($"{shape},{weights},{matrix.Kernel},{dispatch},{pair + 1},{(csFirst ? "csharp" : "rust")},{repeats},{cs},{rs},0");
            }
            Check();
            Array.Sort(csTimes);
            Array.Sort(rustTimes);
            Array.Sort(ratios);
            var median = Percentile(ratios, 0.5);
            logSum += Math.Log(median);
            Console.WriteLine($"{shape,-18} {isa,-20} {Percentile(csTimes, .5),8:F3} {Percentile(rustTimes, .5),10:F3} {median,9:F3}x [{Percentile(ratios, .25):F3}, {Percentile(ratios, .75):F3}]");
        }
        else Console.WriteLine($"{shape,-18} {isa,-20} OK");
        process.StandardInput.Close();
        process.WaitForExit();
        if (process.ExitCode != 0) throw new InvalidOperationException(process.StandardError.ReadToEnd());
    }
    Console.WriteLine($"{checkedValues} outputs bit-identical, 0 managed bytes in timed C# calls.");
    if (!verify) Console.WriteLine($"Geometric mean of paired median speedups (Rust time / C# time): {Math.Exp(logSum / suite.Length):F4}x");
}
finally { temp.Delete(true); }

static double Percentile(double[] sorted, double p)
{
    var pos = (sorted.Length - 1) * p;
    var low = (int)pos;
    return sorted[low] + (pos - low) * (sorted[(int)Math.Ceiling(pos)] - sorted[low]);
}
