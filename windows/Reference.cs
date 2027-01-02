using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

namespace TinyAsr.Benchmark;

internal sealed class Reference : IDisposable
{
    readonly Process process;
    internal string Digest { get; }

    internal Reference(RunOptions options, string model, string vad, int offlineThreads)
    {
        using var file = File.OpenRead(options.Rust);
        Digest = Convert.ToHexString(SHA256.HashData(file));
        var expected = Assembly.GetExecutingAssembly().GetCustomAttributes<AssemblyMetadataAttribute>()
            .FirstOrDefault(a => a.Key == "ReferenceSha256")?.Value;
        if (!options.CustomRust && !Digest.Equals(expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Rust-Datei passt nicht zu diesem Build. Bitte das ZIP erneut entpacken.");
        var start = new ProcessStartInfo(options.Rust)
        {
            UseShellExecute = false, CreateNoWindow = true,
            ArgumentList = {model, vad},
            RedirectStandardInput = true, RedirectStandardOutput = true,
            StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8
        };
        if (offlineThreads != 0) start.ArgumentList.Add(offlineThreads.ToString());
        process = Process.Start(start) ?? throw new InvalidOperationException("Rust-Start fehlgeschlagen.");
    }

    internal LiveMeasurement Measure(string path, CancellationToken token)
    {
        if (path.IndexOfAny(['\n','\r','\t']) >= 0) throw new InvalidDataException("Ungültiger Audiopfad.");
        process.StandardInput.WriteLine(path);
        string? row = process.StandardOutput.ReadLineAsync(token).AsTask()
            .WaitAsync(TimeSpan.FromMinutes(5), token).GetAwaiter().GetResult();
        if (row == null) throw new InvalidDataException("Rust lieferte kein Ergebnis.");
        return LiveMeasurement.FromRust(row);
    }

    public void Dispose()
    {
        try { process.StandardInput.Close(); }
        catch (IOException) { }
        if (!process.WaitForExit(2000))
        {
            try { process.Kill(); }
            catch (InvalidOperationException) { }
        }
        process.Dispose();
    }
}
