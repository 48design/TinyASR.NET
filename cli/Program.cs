using TinyAsr;
using System.Diagnostics;
using System.Runtime.InteropServices;

if (args.Length < 2) { Console.Error.WriteLine("Transcribe fr-de.tzf[.gz] audio.f32 ..."); return 1; }
using var recognizer = new Recognizer(args[0]);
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
        var timer = Stopwatch.StartNew();
        string result;
        if (live)
        {
            var stream = recognizer.StartStream();
            for (int i = 0; i < pcm.Length; i += 1600) stream.Push(pcm.Slice(i, Math.Min(1600, pcm.Length - i)));
            result = stream.Finish();
        }
        else result = recognizer.Transcribe(pcm, int.Parse(Environment.GetEnvironmentVariable("TINYASR_BEAM") ?? "1"));
        Console.WriteLine($"{path}\t{live}\t{timer.ElapsedMilliseconds}\t{result}");
    }
}
return 0;
