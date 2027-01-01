using System.Diagnostics;
using System.Runtime.InteropServices;
using TinyAsr;

if (args is ["--soak", ..]) { Soak.Run(args); return; }
var options = new LiveOptions();
while (args is [var flag, ..] && flag.StartsWith("--", StringComparison.Ordinal))
{
    if (flag == "--fast-finish") options = options with { FastFinish = true };
    else if (flag.StartsWith("--refresh-ms=", StringComparison.Ordinal))
        options = options with { RefreshInterval = TimeSpan.FromMilliseconds(int.Parse(flag[13..])) };
    else throw new ArgumentException(flag);
    args = args[1..];
}
if (args.Length < 5) throw new ArgumentException("Expected model.tzf silero.onnx rust-executable-or-dash rounds audio.pcm ...");
int rounds = int.Parse(args[3]);
ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rounds);
using var model = new Recognizer(args[0], "de");
using var rust = args[2] == "-" ? null : Process.Start(new ProcessStartInfo(args[2])
{
    ArgumentList = {args[0], args[1]}, RedirectStandardInput = true, RedirectStandardOutput = true, UseShellExecute = false
}) ?? throw new InvalidOperationException("Failed to start Rust");
Console.WriteLine("round\tclip\tengine\ttotal_us\tfinish_us\tpush_p95_us\tpush_max_us\tpartials\tallocated_bytes\ttext");
for (int round = 0; round <= rounds; round++)
for (int i = round == 0 ? args.Length - 1 : 4; i < args.Length; i++)
{
    string file = args[i];
    if (file.IndexOfAny(['\n','\r','\t']) >= 0) throw new InvalidDataException("Invalid path");
    var bytes = File.ReadAllBytes(file);
    if (bytes.Length == 0 || bytes.Length % 4 != 0) throw new InvalidDataException(file);
    var pcm = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
    for (int pass = 0; pass < (rust == null ? 1 : 2); pass++)
    {
        bool reference = rust != null && ((round + i + pass) & 1) != 0;
        string data;
        if (reference)
        {
            rust!.StandardInput.WriteLine(file);
            data = rust.StandardOutput.ReadLine() ?? throw new InvalidDataException("Missing Rust row");
        }
        else data = Measure(model.StartLive(args[1], options), pcm);
        Console.WriteLine($"{round}\t{i-4}\t{(reference ? "rust" : "csharp")}\t{data}");
    }
}
if (rust != null)
{
    rust.StandardInput.Close();
    rust.WaitForExit();
    if (rust.ExitCode != 0) throw new InvalidDataException("Rust reference failed");
}

static string Measure(Recognizer.LiveSession live, ReadOnlySpan<float> pcm)
{
    var times = new long[(pcm.Length + 1599) / 1600];
    int partials = 0;
    List<Word> words = [];
    void Accept(LiveEvent[] events)
    {
        foreach (var ev in events)
            switch (ev)
            {
                case LiveEvent.Commit(var ws): words.AddRange(ws); break;
                case LiveEvent.Replace(var ws): words = [.. ws]; break;
                case LiveEvent.Partial(var open, var tail) when open.Length + tail.Length > 0: partials++; break;
            }
    }
    long before = GC.GetAllocatedBytesForCurrentThread();
    long start = Stopwatch.GetTimestamp();
    for (int i = 0; i < pcm.Length; i += 1600)
    {
        long at = Stopwatch.GetTimestamp();
        var events = live.Push(pcm.Slice(i, Math.Min(1600, pcm.Length - i)));
        times[i/1600] = Stopwatch.GetElapsedTime(at).Ticks / 10;
        Accept(events);
    }
    long t = Stopwatch.GetTimestamp();
    var last = live.Finish();
    long finish = Stopwatch.GetElapsedTime(t).Ticks / 10;
    Accept(last);
    long elapsed = Stopwatch.GetElapsedTime(start).Ticks / 10;
    long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
    Array.Sort(times);
    var text = new System.Text.StringBuilder();
    foreach (var word in words)
    {
        if (text.Length != 0 && !word.Join) text.Append(' ');
        text.Append(word.Text);
    }
    return $"{elapsed}\t{finish}\t{times[(times.Length*95+99)/100-1]}\t{times[^1]}\t{partials}\t{allocated}\t{text}";
}
