using TinyAsr;
using System.Diagnostics;
using System.Runtime.InteropServices;

if (args.Length < 2) { Console.Error.WriteLine("Transcribe fr-de.tzf[.gz] audio.f32 ..."); return 1; }
if (args[0] == "--report")
{
    try
    {
        SpeechReport.Print(args[1], args.Length > 2 ? args[2] : null);
        return 0;
    }
    catch (Exception ex) when (ex is IOException or InvalidDataException or FormatException or OverflowException or UnauthorizedAccessException)
    {
        Console.Error.WriteLine(ex.Message);
        return 1;
    }
}
using var recognizer = new Recognizer(args[0], Environment.GetEnvironmentVariable("TINYASR_LANGUAGE") ?? "de");
if (args[1] == "--sessions")
{
    if (args.Length < 4) throw new ArgumentException("Expected model, --sessions, Silero path and recording(s).");
    Sessions.Compare(recognizer, args[2], args[3..]);
    return 0;
}
if (args[1] == "--compare")
{
    if (args.Length < 5 || !int.TryParse(args[3], out int rounds) || rounds < 1)
        throw new ArgumentException("Expected uncompressed model, --compare, Rust executable, round count and recording(s).");
    if (recognizer.Languages.Count < 2 || recognizer.Languages[1] != (Environment.GetEnvironmentVariable("TINYASR_LANGUAGE") ?? "de"))
        throw new ArgumentException("The Rust reference requires language index 1.");
    Compare(recognizer, args[0], args[2], rounds, args[4..]);
    return 0;
}
foreach (var path in args.Skip(1))
{
    var pcm = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path).AsSpan());
    if (Environment.GetEnvironmentVariable("TINYASR_VAD") is string vad)
    {
        var conversation = new Conversation(recognizer, vad);
        foreach (var segment in conversation.Push(pcm).Concat(conversation.Finish())) Console.WriteLine(segment);
        continue;
    }
    foreach (bool live in new[] { false, true })
    {
        var (ms, _, result) = Measure(recognizer, pcm, live, int.Parse(Environment.GetEnvironmentVariable("TINYASR_BEAM") ?? "1"));
        Console.WriteLine($"{path}\t{live}\t{ms}\t{result}");
    }
}
return 0;

static (long Milliseconds, long Bytes, string Text) Measure(Recognizer model, ReadOnlySpan<float> pcm, bool live, int beam)
{
    long before = GC.GetAllocatedBytesForCurrentThread();
    long start = Stopwatch.GetTimestamp();
    string result;
    if (live)
    {
        var stream = model.StartStream();
        for (int i = 0; i < pcm.Length; i += 1600)
            stream.Push(pcm.Slice(i, Math.Min(1600, pcm.Length - i)));
        result = stream.Finish();
    }
    else result = model.Transcribe(pcm, beam);
    return ((long)Stopwatch.GetElapsedTime(start).TotalMilliseconds, GC.GetAllocatedBytesForCurrentThread() - before, result);
}

static void Compare(Recognizer model, string weights, string binary, int rounds, string[] paths)
{
    using var rust = Process.Start(new ProcessStartInfo(binary)
    {
        ArgumentList = { weights, "--stdin" },
        UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true
    }) ?? throw new InvalidOperationException("Could not start Rust reference");
    Console.WriteLine("round\tclip\tengine\tlive\tms\tmanaged_bytes\ttext");
    for (int round = 0; round <= rounds; round++)
    {
        for (int clip = 0; clip < paths.Length; clip++)
        {
            if (round == 0 && clip != paths.Length - 1) continue;
            var path = paths[clip];
            if (path.IndexOfAny(['\r', '\n', '\t']) >= 0) throw new ArgumentException("Invalid path");
            var pcm = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path).AsSpan());
            for (int pass = 0; pass < 2; pass++)
            {
                bool reference = ((round + clip + pass) & 1) == 1;
                if (reference) rust.StandardInput.WriteLine(path);
                foreach (bool live in new[] { false, true })
                {
                    if (reference)
                    {
                        var parts = rust.StandardOutput.ReadLine()?.Split('\t', 4);
                        if (parts is not { Length: 4 } || parts[0] != path || bool.Parse(parts[1]) != live)
                            throw new InvalidDataException("Unexpected Rust output");
                        Console.WriteLine($"{round}\t{clip}\trust\t{live}\t{long.Parse(parts[2])}\t\t{parts[3]}");
                    }
                    else
                    {
                        var (ms, bytes, text) = Measure(model, pcm, live, 1);
                        Console.WriteLine($"{round}\t{clip}\tcsharp\t{live}\t{ms}\t{bytes}\t{text}");
                    }
                }
            }
        }
    }
    rust.StandardInput.Close();
    rust.WaitForExit();
    if (rust.ExitCode != 0) throw new InvalidOperationException($"Rust exited with {rust.ExitCode}");
}
