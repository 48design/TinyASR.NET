using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime.Cuda;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using TinyAsr.Gpu;

namespace TinyAsr.Benchmark;

internal static class Machine
{
    internal static string Cpu()
    {
        if (!X86Base.IsSupported) return RuntimeInformation.ProcessArchitecture.ToString();
        Span<int> fields = stackalloc int[12];
        for (int i = 0; i < fields.Length; i += 4)
            (fields[i], fields[i+1], fields[i+2], fields[i+3]) = X86Base.CpuId(unchecked((int)0x80000002) + i/4, 0);
        return Encoding.ASCII.GetString(MemoryMarshal.AsBytes(fields)).Trim('\0', ' ');
    }

    internal static IlgpuAccelerator? Cuda(RunOptions options, out string? error)
    {
        error = null;
        if (options.CpuOnly) { error = "Per Startoption deaktiviert."; return null; }
        try
        {
            int index = options.Device ?? 0;
            if (options.Device == null)
            {
                using var context = Context.Create(builder => builder.Cuda());
                int i = 0;
                bool found = false;
                foreach (var device in context.GetCudaDevices())
                {
                    found = true;
                    if (device.Name.Contains("4090", StringComparison.Ordinal)) { index = i; break; }
                    i++;
                }
                if (!found) { error = "Keine NVIDIA-CUDA-GPU gefunden."; return null; }
            }
            return IlgpuAccelerator.TryCreateCuda(out error, index, options.Profile, options.Packed);
        }
        catch (Exception ex) { error = ex.GetBaseException().Message; return null; }
    }
}

internal static class Runner
{
    const long ForcedMinimum = 16L * 1024 * 1024;
    sealed record Mode(string Name, Recognizer? Model, LiveOptions? Settings, bool IsGpu, bool IsAuto, bool Blocks);

    internal static Report Run(RunOptions options,
        (string Model, string Vad, (string Id, string Path, string Reference)[] Clips) files,
        string folder, int offlineThreads, Action<string> log, CancellationToken token)
    {
        bool live = offlineThreads == 0;
        var clips = options.Quick ? files.Clips[..4] : files.Clips;
        using var rust = new Reference(options, files.Model, files.Vad, offlineThreads);
        int threads = Math.Max(1, offlineThreads);
        var detector = live ? null : new SpeechDetector(files.Vad);
        long cpuStart = Stopwatch.GetTimestamp();
        using var cpu = new Recognizer(files.Model, "de", threads);
        double cpuMs = Stopwatch.GetElapsedTime(cpuStart).TotalMilliseconds;
        long deviceStart = Stopwatch.GetTimestamp();
        using var accelerator = Machine.Cuda(options, out var error);
        var cuda = accelerator;
        double deviceMs = Stopwatch.GetElapsedTime(deviceStart).TotalMilliseconds;
        int projectionsChecked = 0, blocksChecked = 0;
        if (cuda != null)
        {
            try
            {
                projectionsChecked = DeviceChecks.Verify(cuda);
                blocksChecked = DeviceChecks.VerifyBlocks(cuda);
                log($"CUDA · {projectionsChecked} Projektionswerte und {blocksChecked} Blockwerte geprüft");
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                error = "CUDA-Selbsttest fehlgeschlagen · " + ex.GetBaseException().Message;
                cuda = null;
            }
        }
        var report = new Report(rust.Digest, options, clips.Length, cuda?.Name, error, offlineThreads)
        {
            ProjectionValuesChecked = projectionsChecked, BlockValuesChecked = blocksChecked
        };
        report.ModelLoadMs.Add("C# CPU", cpuMs);
        if (cuda != null) report.CudaInitMs = deviceMs;
        log(cuda == null ? $"CUDA übersprungen · {error}" : $"CUDA · {cuda.Name} · Init {deviceMs:F0} ms");

        var modes = new List<Mode> { new("Rust", null, null, false, false, false) };
        var matched = new LiveOptions { BeamWidth = 4, RefreshInterval = TimeSpan.FromMilliseconds(320) };
        var fast = matched with { RefreshInterval = TimeSpan.FromMilliseconds(3200), FastFinish = true };
        void Add(string name, Recognizer model, bool gpu, bool auto = false, bool blocks = false)
        {
            modes.Add(new(name, model, live ? matched : null, gpu, auto, blocks));
            if (live) modes.Add(new(name + " Fast", model, fast, gpu, auto, blocks));
        }

        Recognizer? OpenGpu(string name, bool blocks, bool auto = false)
        {
            if (cuda == null) return null;
            long start = Stopwatch.GetTimestamp();
            try
            {
                var hardware = new HardwareOptions
                {
                    MaxThreads = threads, AutoTune = false, Accelerator = cuda,
                    RequireDeviceSpeedup = auto, MinimumDeviceOperations = auto ? 64L * 1024 * 1024 : ForcedMinimum,
                    UseFeedForwardBlocks = blocks
                };
                var model = new Recognizer(files.Model, "de", hardware);
                report.ModelLoadMs.Add(name, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                if (model.AcceleratorError == null)
                {
                    Add(name, model, true, auto, blocks);
                    return model;
                }
                report.Rejected[name] = model.AcceleratorError;
                model.Dispose();
            }
            catch (Exception ex) { report.Rejected[name] = ex.GetBaseException().Message; }
            log($"{name} übersprungen · {report.Rejected[name]}");
            return null;
        }

        Add("C# CPU", cpu, false);
        using var standalone = options.Compare ? OpenGpu("C# CUDA Proj", false) : null;
        using var fused = OpenGpu("C# CUDA", true);
        using var adaptive = options.Compare ? OpenGpu("C# Auto", true, true) : null;
        modes = modes.OrderBy(m => m.Settings?.FastFinish == true).ToList();
        int target = clips.Length * options.Rounds * modes.Count, done = 0;
        log($"Warm-up · {clips.Length} Aufnahmen · Durchläufe {options.Rounds} · {(live ? 100 : 1000)}-ms-Pakete");
        for (int round = 0; round <= options.Rounds; round++)
        for (int i = round == 0 ? clips.Length - 1 : 0; i < clips.Length; i++)
        {
            var (id, path, reference) = clips[i];
            var bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0 || bytes.Length % 4 != 0) throw new InvalidDataException(id);
            var pcm = MemoryMarshal.Cast<byte, float>(bytes.AsSpan()).ToArray();
            var digest = Convert.ToHexString(SHA256.HashData(bytes));
            var words = GermanWer.Words(reference);
            if (words.Length == 0) throw new InvalidDataException($"Leere Referenz {id}.");
            for (int pass = 0; pass < modes.Count; pass++)
            {
                token.ThrowIfCancellationRequested();
                var mode = modes[(pass + i + round) % modes.Count];
                if (round > 0) done++;
                if (report.Rejected.ContainsKey(mode.Name)) continue;
                string step = round == 0 ? "Warm-up" : $"{done,2}/{target}";
                log($"{step,-7}   {id}   {mode.Name}");
                long projections = mode.Model?.AcceleratedProjections ?? 0;
                long blocks = mode.Model?.AcceleratedFeedForwardBlocks ?? 0;
                LiveMeasurement measurement;
                GpuProfile? counters = null;
                try
                {
                    if (mode.IsGpu) cuda!.ResetProfile();
                    measurement = mode.Model == null ? rust.Measure(path, token)
                        : live ? LiveMeasurement.Measure(mode.Model.StartLive(files.Vad, mode.Settings), pcm, token)
                        : Offline(mode.Model, pcm, detector!, token);
                    if (!live && measurement.PushMaxUs > 0)
                        throw new InvalidDataException("Die Rust-Referenz unterstützt keinen Offline-Vergleich. Bitte neu bauen.");
                    projections = (mode.Model?.AcceleratedProjections ?? 0) - projections;
                    blocks = (mode.Model?.AcceleratedFeedForwardBlocks ?? 0) - blocks;
                    if (mode.IsGpu)
                    {
                        counters = cuda!.GetProfile();
                        if (mode.Model!.AcceleratorError is string detail) throw new InvalidOperationException(detail);
                        if (!mode.IsAuto && round > 0 && (projections == 0 || mode.Blocks && blocks == 0))
                            throw new InvalidOperationException("Erzwungener CUDA-Pfad ohne bestätigte Ausführung.");
                    }
                }
                catch (Exception ex) when (mode.IsGpu && ex is not OperationCanceledException)
                {
                    foreach (var m in modes.Where(m => m.Model == mode.Model))
                        report.Rejected[m.Name] = ex.GetBaseException().Message;
                    log($"{mode.Name} verworfen · {report.Rejected[mode.Name]}");
                    continue;
                }
                if (round == 0)
                {
                    report.Warmup.Add(new(mode.Name, measurement.TotalUs, counters));
                    continue;
                }
                var edits = GermanWer.Distance(words, GermanWer.Words(measurement.Text));
                report.Rows.Add(new(round, id, mode.Name, projections > 0, pcm.Length, digest, projections,
                    words.Length, edits, reference, measurement, blocks, counters));
                log($"          {measurement.TotalUs / 1e6:F2} s    {edits}/{words.Length} Wortfehler" +
                    (mode.IsGpu ? $"    {projections} Projektionen · {blocks} Blöcke" : ""));
            }
            if (round > 0) report.Checkpoint(folder);
        }
        if (adaptive != null) report.DeviceSelections = adaptive.DeviceSelections.ToArray();
        report.Finish(folder, modes.Select(m => m.Name));
        return report;
    }

    static LiveMeasurement Offline(Recognizer model, float[] pcm, SpeechDetector detector, CancellationToken token)
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        long start = Stopwatch.GetTimestamp();
        string text = string.Join(" ", model.TranscribeRecording(pcm, detector, 4, token).Select(s => s.Text));
        long elapsed = Stopwatch.GetElapsedTime(start).Ticks / 10;
        return new(elapsed, 0, 0, 0, 0, GC.GetAllocatedBytesForCurrentThread() - before, text);
    }
}
