using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Text;
using System.Text.Json;

namespace TinyAsr.Benchmark;

internal sealed record Observation(int Round, string Clip, string Engine, bool UsesCuda, int Samples, string PcmSha256,
    long CudaProjections, int Words, int Errors, string Reference, LiveMeasurement Timing);

internal sealed record Summary(string Engine, double Seconds, double RustRatio, double AudioPerSecond,
    double Wer, int Errors, int Words, double MedianFinishMs, double MaxFinishMs, double MedianPushP95Ms,
    double MaxPushMs, long? ManagedBytes, long CudaProjections, int Partials);

internal sealed partial class Report(string digest, RunOptions options, int clips, string? gpu, string? error)
{
    public DateTimeOffset Started { get; } = DateTimeOffset.Now;
    public string Cpu { get; } = Machine.Cpu();
    public string Platform { get; } = RuntimeInformation.OSDescription;
    public string Runtime { get; } = RuntimeInformation.FrameworkDescription;
    public string Version { get; } = typeof(Report).Assembly.GetName().Version!.ToString();
    public int LogicalProcessors { get; } = Environment.ProcessorCount;
    public string Simd { get; } = AvxVnni.V512.IsSupported ? "AVX-512 VNNI" :
        AvxVnni.IsSupported ? "AVX-VNNI" : Avx2.IsSupported ? "AVX2" : "128 bit / scalar";
    public string RustSha256 { get; } = digest;
    public bool CustomReference { get; } = options.CustomRust;
    public string? Gpu { get; } = gpu;
    public string? CudaError { get; set; } = error;
    public int Clips { get; } = clips;
    public int Rounds { get; } = options.Rounds;
    public double AudioSeconds { get; private set; }
    public List<Observation> Rows { get; } = [];
    public List<Summary> Summaries { get; } = [];

    static double Median(IEnumerable<long> values)
    {
        var items = values.Order().ToArray();
        return (items[items.Length / 2] + (double)items[(items.Length - 1) / 2]) / 2000;
    }

    internal void Checkpoint(string folder)
    {
        var text = new StringBuilder("round\tclip\tengine\taudio_samples\ttotal_us\tfinish_us\tpush_p95_us\tpush_max_us\tpartials\tallocated_bytes\tcuda_projections\tedits\twords\n");
        foreach (var r in Rows)
        {
            var t = r.Timing;
            text.AppendLine($"{r.Round}\t{r.Clip}\t{r.Engine}\t{r.Samples}\t{t.TotalUs}\t{t.FinishUs}\t{t.PushP95Us}\t{t.PushMaxUs}\t{t.Partials}\t{t.ManagedBytes?.ToString() ?? "NA"}\t{r.CudaProjections}\t{r.Errors}\t{r.Words}");
        }
        Save(folder, "Measurements.tsv", text.ToString());
    }

    internal void Finish(string folder)
    {
        if (CudaError != null) Rows.RemoveAll(r => r.UsesCuda);
        var reference = Rows.Where(r => r.Engine == "Rust").OrderBy(r => r.Round).ThenBy(r => r.Clip).ToArray();
        if (reference.Length != Rounds * Clips || reference.DistinctBy(r => (r.Round, r.Clip)).Count() != reference.Length)
            throw new InvalidDataException("Rust-Vergleich unvollständig.");
        var rustSeconds = reference.Sum(r => r.Timing.TotalUs) / 1e6;
        AudioSeconds = reference.Sum(r => (long)r.Samples) / 16000d / Rounds;
        foreach (var engine in new[] { "Rust", "C# CPU", "C# CUDA", "C# CPU Fast", "C# CUDA Fast" })
        {
            if (engine.Contains("CUDA") && CudaError != null) continue;
            var rows = Rows.Where(r => r.Engine == engine).OrderBy(r => r.Round).ThenBy(r => r.Clip).ToArray();
            if (rows.Length != reference.Length || rows.Where((r, i) => r.Round != reference[i].Round ||
                r.Clip != reference[i].Clip || r.PcmSha256 != reference[i].PcmSha256 || r.Words != reference[i].Words ||
                r.UsesCuda && r.CudaProjections <= 0).Any())
                throw new InvalidDataException($"Messdaten für {engine} nicht vergleichbar.");
            var seconds = rows.Sum(r => r.Timing.TotalUs) / 1e6;
            int words = rows.Sum(r => r.Words), errors = rows.Sum(r => r.Errors);
            Summaries.Add(new(engine, seconds, rustSeconds / seconds, AudioSeconds * Rounds / seconds,
                errors * 100d / words, errors, words, Median(rows.Select(r => r.Timing.FinishUs)),
                rows.Max(r => r.Timing.FinishUs) / 1000d, Median(rows.Select(r => r.Timing.PushP95Us)),
                rows.Max(r => r.Timing.PushMaxUs) / 1000d, engine == "Rust" ? null : rows.Sum(r => r.Timing.ManagedBytes!.Value),
                rows.Sum(r => r.CudaProjections), rows.Sum(r => r.Timing.Partials)));
        }
        Checkpoint(folder);
        Save(folder, "Benchmark.json", JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
        Save(folder, "Benchmark.html", Html());
    }

    static void Save(string folder, string name, string content)
    {
        var path = Path.Combine(folder, name);
        File.WriteAllText(path + ".tmp", content);
        File.Move(path + ".tmp", path, true);
    }
}
