using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Text;
using System.Text.Json;
using TinyAsr.Gpu;

namespace TinyAsr.Benchmark;

internal sealed record Observation(int Round, string Clip, string Engine, bool UsesCuda, int Samples, string PcmSha256,
    long CudaProjections, int Words, int Errors, string Reference, LiveMeasurement Timing, long CudaBlocks, GpuProfile? Device);

internal sealed record Warmup(string Engine, long TotalUs, GpuProfile? Device);

internal sealed record DeviceTotals(long UploadCalls, long DownloadCalls, long UploadBytes, long DownloadBytes,
    long KernelLaunches, long Allocations, long PeakResidentBytes, double UploadMs, double DownloadMs,
    double QuantizeMs, double MultiplyMs, double HostWaitMs, double InferenceMs)
{
    internal static DeviceTotals? Sum(Observation[] rows)
    {
        var samples = rows.Select(r => r.Device).OfType<GpuProfile>().ToArray();
        if (samples.Length == 0) return null;
        return new(samples.Sum(x => x.UploadCalls), samples.Sum(x => x.DownloadCalls),
            samples.Sum(x => x.UploadBytes), samples.Sum(x => x.DownloadBytes), samples.Sum(x => x.KernelLaunches),
            samples.Sum(x => x.Allocations), samples.Max(x => x.PeakResidentBytes), samples.Sum(x => x.UploadMs),
            samples.Sum(x => x.DownloadMs), samples.Sum(x => x.QuantizeMs), samples.Sum(x => x.MultiplyMs),
            samples.Sum(x => x.HostWaitMs), samples.Sum(x => x.InferenceMs));
    }
}

internal sealed record Summary(string Engine, double Seconds, double RustRatio, double AudioPerSecond,
    double Wer, int Errors, int Words, double MedianFinishMs, double MaxFinishMs, double MedianPushP95Ms,
    double MaxPushMs, long? ManagedBytes, long CudaProjections, int Partials,
    double[] RoundSeconds, double CpuRatio, double MedianClipMs, double P95ClipMs, double MaxClipMs, double P95FinishMs,
    int ChangedTranscripts, int WordEditsFromCpu, long CudaBlocks, int AcceleratedClips, DeviceTotals? Device)
{
    public double SecondsPerRound => Seconds / RoundSeconds.Length;
}

internal sealed partial class Report(string digest, RunOptions options, int clips, string? gpu, string? error, int offlineThreads)
{
    public DateTimeOffset Started { get; } = DateTimeOffset.Now;
    public string Cpu { get; } = Machine.Cpu();
    public string Platform { get; } = RuntimeInformation.OSDescription;
    public string Runtime { get; } = RuntimeInformation.FrameworkDescription;
    public string Version { get; } = typeof(Report).Assembly.GetName().Version!.ToString();
    public string Build { get; } = typeof(Report).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion;
    public int LogicalProcessors { get; } = Environment.ProcessorCount;
    public string Simd { get; } = AvxVnni.V512.IsSupported ? "AVX-512 VNNI" :
        AvxVnni.IsSupported ? "AVX-VNNI" : Avx2.IsSupported ? "AVX2" : "128 bit / scalar";
    public string RustSha256 { get; } = digest;
    public bool CustomReference { get; } = options.CustomRust;
    public bool Offline { get; } = offlineThreads != 0;
    public int Threads { get; } = Math.Max(1, offlineThreads);
    public bool Comparison { get; } = options.Compare;
    public bool AllSuites { get; } = options.AllSuites;
    public bool Profiling { get; } = options.Profile;
    public bool PackedRequested { get; } = options.Packed;
    public string? Gpu { get; } = gpu;
    public string? CudaError { get; } = error;
    public Dictionary<string, string> Rejected { get; } = [];
    public int ProjectionValuesChecked { get; set; }
    public int BlockValuesChecked { get; set; }
    public double? CudaInitMs { get; set; }
    public Dictionary<string, double> ModelLoadMs { get; } = [];
    public List<Warmup> Warmup { get; } = [];
    public DeviceSelection[] DeviceSelections { get; set; } = [];
    public int Clips { get; } = clips;
    public int Rounds { get; } = options.Rounds;
    public double AudioSeconds { get; private set; }
    public List<Observation> Rows { get; } = [];
    public List<Summary> Summaries { get; } = [];

    static double Median(long[] sorted) =>
        (sorted[sorted.Length / 2] + (double)sorted[(sorted.Length - 1) / 2]) / 2000;
    static double P95(long[] sorted) => sorted[(sorted.Length * 95 + 99) / 100 - 1] / 1000d;

    internal void Checkpoint(string folder)
    {
        var text = new StringBuilder("round\tclip\tengine\taudio_samples\ttotal_us\tfinish_us\tpush_p95_us\tpush_max_us\tpartials\tallocated_bytes\tcuda_projections\tedits\twords\tcuda_blocks\tupload_bytes\tdownload_bytes\tkernel_launches\n");
        foreach (var r in Rows)
        {
            var t = r.Timing;
            text.AppendLine($"{r.Round}\t{r.Clip}\t{r.Engine}\t{r.Samples}\t{t.TotalUs}\t{t.FinishUs}\t{t.PushP95Us}\t{t.PushMaxUs}\t{t.Partials}\t{t.ManagedBytes?.ToString() ?? "NA"}\t{r.CudaProjections}\t{r.Errors}\t{r.Words}\t{r.CudaBlocks}\t{r.Device?.UploadBytes ?? 0}\t{r.Device?.DownloadBytes ?? 0}\t{r.Device?.KernelLaunches ?? 0}");
        }
        Save(folder, "Measurements.tsv", text.ToString());
    }

    internal void Finish(string folder, IEnumerable<string> engines)
    {
        Rows.RemoveAll(r => Rejected.ContainsKey(r.Engine));
        Observation[] Series(string name) => Rows.Where(r => r.Engine == name).OrderBy(r => r.Round).ThenBy(r => r.Clip).ToArray();
        var reference = Series("Rust");
        if (reference.Length != Rounds * Clips || reference.DistinctBy(r => (r.Round, r.Clip)).Count() != reference.Length)
            throw new InvalidDataException("Rust-Vergleich unvollständig.");
        var rustSeconds = reference.Sum(r => r.Timing.TotalUs) / 1e6;
        AudioSeconds = reference.Sum(r => (long)r.Samples) / 16000d / Rounds;
        foreach (string engine in engines.Where(e => !Rejected.ContainsKey(e)))
        {
            var rows = Series(engine);
            if (rows.Length != reference.Length || rows.Where((r, i) => r.Round != reference[i].Round ||
                r.Clip != reference[i].Clip || r.PcmSha256 != reference[i].PcmSha256 || r.Words != reference[i].Words ||
                r.UsesCuda && r.CudaProjections <= 0).Any())
                throw new InvalidDataException($"Messdaten für {engine} nicht vergleichbar.");
            var cpu = Series(engine.EndsWith(" Fast", StringComparison.Ordinal) ? "C# CPU Fast" : "C# CPU");
            int changed = 0, distance = 0;
            for (int i = 0; i < rows.Length; i++)
            {
                if (rows[i].Timing.Text == cpu[i].Timing.Text) continue;
                changed++;
                distance += GermanWer.Distance(GermanWer.Words(cpu[i].Timing.Text), GermanWer.Words(rows[i].Timing.Text));
            }
            var seconds = rows.Sum(r => r.Timing.TotalUs) / 1e6;
            var roundSeconds = rows.GroupBy(r => r.Round).Select(g => g.Sum(r => r.Timing.TotalUs) / 1e6).ToArray();
            int words = rows.Sum(r => r.Words), errors = rows.Sum(r => r.Errors);
            var totals = rows.Select(r => r.Timing.TotalUs).Order().ToArray();
            var finishes = rows.Select(r => r.Timing.FinishUs).Order().ToArray();
            Summaries.Add(new(engine, seconds, rustSeconds / seconds, AudioSeconds * Rounds / seconds,
                errors * 100d / words, errors, words, Median(finishes), finishes[^1] / 1000d,
                Median(rows.Select(r => r.Timing.PushP95Us).Order().ToArray()), rows.Max(r => r.Timing.PushMaxUs) / 1000d,
                engine == "Rust" ? null : rows.Sum(r => r.Timing.ManagedBytes!.Value),
                rows.Sum(r => r.CudaProjections), rows.Sum(r => r.Timing.Partials), roundSeconds,
                cpu.Sum(r => r.Timing.TotalUs) / 1e6 / seconds, Median(totals), P95(totals), totals[^1] / 1000d,
                P95(finishes), changed, distance, rows.Sum(r => r.CudaBlocks), rows.Count(r => r.UsesCuda), DeviceTotals.Sum(rows)));
        }
        Checkpoint(folder);
        if (Profiling)
        {
            var shapes = new StringBuilder("engine\toperation\trows\tinputs\toutputs\tcalls\tquantize_ms\tmultiply_ms\n");
            foreach (var group in Rows.SelectMany(r => (r.Device?.Shapes ?? []).Select(s => (r.Engine, Shape: s)))
                .GroupBy(e => (e.Engine, e.Shape.Operation, e.Shape.Rows, e.Shape.Inputs, e.Shape.Outputs), e => e.Shape)
                .OrderByDescending(g => g.Sum(s => s.QuantizeMs + s.MultiplyMs)))
            {
                var (engine, op, rows, k, n) = group.Key;
                shapes.AppendLine($"{engine}\t{op}\t{rows}\t{k}\t{n}\t{group.Sum(s => s.Calls)}\t{group.Sum(s => s.QuantizeMs):F6}\t{group.Sum(s => s.MultiplyMs):F6}");
            }
            Save(folder, "Shapes.tsv", shapes.ToString());
        }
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
