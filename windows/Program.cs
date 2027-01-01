using System.Diagnostics;
using System.Globalization;
using System.Text;
using TinyAsr.Benchmark;

Console.OutputEncoding = new UTF8Encoding(false);
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var timer = Stopwatch.StartNew();
using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cancellation.Cancel(); };
var pause = OperatingSystem.IsWindows() && !Console.IsInputRedirected && !Console.IsOutputRedirected
    && !args.Contains("--no-pause");
void Log(string message) => Console.WriteLine($"  {timer.Elapsed:mm\\:ss}   {message}");
try
{
    if (args.Contains("--help"))
    {
        Console.WriteLine("TinyASR.Benchmark [--quick] [--rounds N] [--gpu-index N | --cpu-only] [--cache DIR] [--output DIR] [--rust EXE] [--no-open] [--no-pause]");
        return 0;
    }
    var options = RunOptions.Parse(args);
    Console.WriteLine("\n  48DESIGN   /   TinyASR.NET     LIVE BENCHMARK\n  Deutsch   ·   16 kHz   ·   Silero   ·   Beam 4\n");
    Log(Machine.Cpu());
    if (!File.Exists(options.Rust)) throw new FileNotFoundException(
        "Rust-Referenz fehlt. Bitte das komplette ZIP entpacken und den Ordner reference beibehalten.", options.Rust);
    Directory.CreateDirectory(options.Cache);
    Directory.CreateDirectory(options.Output);
    using var lease = new FileStream(Path.Combine(options.Cache, "run.lock"), FileMode.OpenOrCreate,
        FileAccess.ReadWrite, FileShare.None);
    var token = cancellation.Token;
    Log("Modelle und deutsche Sprachaufnahmen prüfen …");
    var files = await Inputs.PrepareAsync(options.Cache, Log, token);
    var folder = Path.Combine(options.Output, DateTime.Now.ToString("yyyy-MM-dd_HH-mm-ss-fff"));
    Directory.CreateDirectory(folder);
    Log("Ergebnisse in " + folder);
    var report = Runner.Run(options, files, folder, Log, token);
    Console.WriteLine();
    foreach (var m in report.Summaries)
        Console.WriteLine($"  {m.Engine,-21} {m.Seconds,8:F2} s    {m.RustRatio,5:F2}× Rust    WER {m.Wer,5:F2}%    Finish {m.MedianFinishMs,6:F1} ms");
    string html = Path.Combine(folder, "Benchmark.html");
    Console.WriteLine("\n  Bericht   " + html);
    if (options.Open)
    {
        try { Process.Start(new ProcessStartInfo(html) { UseShellExecute = true }); }
        catch (Exception ex) { Log("Browser konnte nicht geöffnet werden. " + ex.Message); }
    }
    return 0;
}
catch (OperationCanceledException)
{
    Log("Abgebrochen. Bereits gespeicherte Messdaten bleiben erhalten.");
    return 130;
}
catch (Exception ex)
{
    Console.Error.WriteLine("\n  Benchmark fehlgeschlagen\n  " + ex.GetBaseException().Message);
    return 1;
}
finally
{
    if (pause)
    {
        Console.Write("\n  Eingabetaste zum Schließen … ");
        Console.ReadLine();
    }
}

internal sealed record RunOptions(string Cache, string Output, string Rust, bool CustomRust, bool Quick, bool CpuOnly,
    int? Device, int Rounds, bool Open)
{
    internal static RunOptions Parse(string[] args)
    {
        var root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "48DESIGN", "TinyASR.Benchmark");
        string cache = Path.Combine(root, "cache"), output = Path.Combine(root, "reports");
        string rust = Path.Combine(AppContext.BaseDirectory, "reference", "tinyasr-reference.exe");
        int? device = null;
        int rounds = 1;
        bool quick = false, cpu = false, custom = false, open = OperatingSystem.IsWindows();
        for (int i = 0; i < args.Length; i++)
        {
            string Value() => ++i < args.Length ? args[i] : throw new ArgumentException("Argument fehlt.");
            switch (args[i])
            {
                case "--quick": quick = true; break;
                case "--cpu-only": cpu = true; break;
                case "--gpu-index": device = int.Parse(Value()); break;
                case "--rounds": rounds = int.Parse(Value()); break;
                case "--cache": cache = Value(); break;
                case "--output": output = Value(); break;
                case "--rust": rust = Value(); custom = true; break;
                case "--no-open": open = false; break;
                case "--no-pause": break;
                default: throw new ArgumentException("Unbekannte Option " + args[i]);
            }
        }
        if (device < 0 || device.HasValue && cpu || rounds is < 1 or > 20)
            throw new ArgumentException("Optionen prüfen. Erlaubt sind 1–20 Durchläufe und ein nichtnegativer GPU-Index.");
        return new(Path.GetFullPath(cache), Path.GetFullPath(output), Path.GetFullPath(rust), custom,
            quick, cpu, device, rounds, open);
    }
}
