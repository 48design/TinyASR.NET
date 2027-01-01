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
            return IlgpuAccelerator.TryCreateCuda(out error, index);
        }
        catch (Exception ex) { error = ex.GetBaseException().Message; return null; }
    }
}

internal static class Runner
{
    const long DeviceMinimum = 16L * 1024 * 1024;
    sealed record Mode(string Name, Recognizer? Model, bool UsesCuda, LiveOptions? Settings);

    internal static Report Run(RunOptions options,
        (string Model, string Vad, (string Id, string Path, string Reference)[] Clips) files,
        string folder, Action<string> log, CancellationToken token)
    {
        var clips = options.Quick ? files.Clips[..4] : files.Clips;
        using var rust = new Reference(options, files.Model, files.Vad);
        using var cpu = new Recognizer(files.Model, "de");
        using var cuda = Machine.Cuda(options, out var error);
        using var hybrid = OpenGpu(files.Model, cuda, ref error);
        log(hybrid == null ? $"CUDA übersprungen · {error}" : $"CUDA · {cuda!.Name}");
        var matched = new LiveOptions { RefreshInterval = TimeSpan.FromMilliseconds(320) };
        var fast = new LiveOptions { FastFinish = true };
        var modes = new List<Mode>
        {
            new("Rust", null, false, null),
            new("C# CPU", cpu, false, matched),
            new("C# CPU Fast", cpu, false, fast)
        };
        if (hybrid != null)
        {
            modes.Insert(2, new("C# CUDA", hybrid, true, matched));
            modes.Add(new("C# CUDA Fast", hybrid, true, fast));
        }
        var report = new Report(rust.Digest, options, clips.Length, cuda?.Name, error);
        int target = clips.Length * options.Rounds * modes.Count, done = 0;
        log($"Warm-up · {clips.Length} Aufnahmen · Durchläufe {options.Rounds} · 100-ms-Pakete");
        for (int round = 0; round <= options.Rounds; round++)
        for (int i = round == 0 ? clips.Length - 1 : 0; i < clips.Length; i++)
        {
            var (id, path, reference) = clips[i];
            var bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0 || bytes.Length % 4 != 0) throw new InvalidDataException(id);
            var pcm = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            var digest = Convert.ToHexString(SHA256.HashData(bytes));
            var words = GermanWer.Words(reference);
            if (words.Length == 0) throw new InvalidDataException($"Leere Referenz {id}.");
            for (int pass = 0; pass < modes.Count; pass++)
            {
                token.ThrowIfCancellationRequested();
                var mode = modes[(pass + i + round) % modes.Count];
                if (round > 0) done++;
                if (mode.UsesCuda && report.CudaError != null) continue;
                string step = round == 0 ? "Warm-up" : $"{done,2}/{target}";
                log($"{step,-7}   {id}   {mode.Name}");
                long projections = mode.Model?.AcceleratedProjections ?? 0;
                LiveMeasurement measurement;
                try
                {
                    measurement = mode.Model == null
                        ? rust.Measure(path, token)
                        : LiveMeasurement.Measure(mode.Model.StartLive(files.Vad, mode.Settings), pcm);
                    projections = (mode.Model?.AcceleratedProjections ?? 0) - projections;
                    if (mode.UsesCuda && (projections == 0 || mode.Model!.AcceleratorError != null))
                        throw new InvalidOperationException(mode.Model?.AcceleratorError ?? "Keine bestätigte CUDA-Projektion.");
                }
                catch (Exception ex) when (mode.UsesCuda && ex is not OperationCanceledException)
                {
                    report.CudaError = ex.GetBaseException().Message;
                    log("CUDA-Lauf verworfen · " + report.CudaError);
                    continue;
                }
                if (round == 0) continue;
                var edits = GermanWer.Distance(words, GermanWer.Words(measurement.Text));
                report.Rows.Add(new(round, id, mode.Name, mode.UsesCuda, pcm.Length, digest, projections,
                    words.Length, edits, reference, measurement));
                log($"          {measurement.TotalUs / 1e6:F2} s    Finish {measurement.FinishUs / 1000d:F1} ms    {edits}/{words.Length} Wortfehler");
            }
            if (round > 0) report.Checkpoint(folder);
        }
        report.Finish(folder);
        return report;
    }

    static Recognizer? OpenGpu(string modelPath, IlgpuAccelerator? device, ref string? error)
    {
        if (device == null) return null;
        try
        {
            var model = new Recognizer(modelPath, "de", new HardwareOptions
            {
                MaxThreads = 1, AutoTune = false, Accelerator = device,
                RequireDeviceSpeedup = false, MinimumDeviceOperations = DeviceMinimum
            });
            if (model.AcceleratorError == null) return model;
            error = model.AcceleratorError;
            model.Dispose();
        }
        catch (Exception ex) { error = ex.GetBaseException().Message; }
        return null;
    }
}
