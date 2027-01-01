using System.Runtime.InteropServices;
using TinyAsr;

internal static class SpeechTests
{
    static void CheckWords(Word[] words, string text, int samples)
    {
        if (string.Join(" ", words.Select(w => w.Text)) != text) throw new Exception("Word text mismatch");
        TimeSpan end = default;
        foreach (var word in words)
        {
            if (word.Start < end || word.End <= word.Start || word.End > TimeSpan.FromSeconds(samples / 16000d))
                throw new Exception($"Invalid time for {word}");
            end = word.End;
        }
    }

    internal static void Run(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Expected fr-de.tzf.gz and one raw speech recording");
        using var model = new Recognizer(args[0]);
        float[] pcm = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[1]).AsSpan()).ToArray();
        if (model.Transcribe([]) != "") throw new Exception("Unexpected text for empty audio.");
        string offline = model.Transcribe(pcm);
        if (string.IsNullOrWhiteSpace(offline)) throw new Exception("Empty offline result");
        CheckWords(model.TranscribeWords(pcm), offline, pcm.Length);
        CheckWords(model.TranscribeWords(pcm, 4), model.Transcribe(pcm, 4), pcm.Length);
        var first = model.StartStream();
        first.Push(pcm);
        var expected = first.Finish();
        if (first.Finish() != expected || string.IsNullOrWhiteSpace(expected)) throw new Exception("Invalid flush");
        try { first.Push([0]); throw new Exception("Closed stream accepted input"); }
        catch (InvalidOperationException) { }
        var second = model.StartStream();
        bool partial = false;
        for (int i = 0; i < pcm.Length; i += 701)
        {
            second.Push(pcm.AsSpan(i, Math.Min(701, pcm.Length - i)));
            partial |= second.Text.Length > 0;
        }
        if (!partial || second.Finish() != expected) throw new Exception("Packet size changed the transcript");
        CheckWords(first.GetWords(), expected, pcm.Length);
        if (!first.GetWords().SequenceEqual(second.GetWords())) throw new Exception("Packet size changed timing");
        if (args.Length > 2)
        {
            var detector = new SpeechDetector(args[2]);
            LiveCacheTests.Run(args[0], pcm, detector);
            LiveTests.Run(model, args[2], pcm);
            RecordingTests.Run(model, args[2], pcm);
            float a = detector.Probability(new float[512]);
            detector.Reset();
            if (!(a < .5f) || detector.Probability(new float[512]) != a) throw new Exception("Invalid VAD reset");
            var recording = new float[pcm.Length + 32 * 16000];
            pcm.CopyTo(recording, 0);
            var file = model.TranscribeRecording(recording, detector).ToArray();
            if (file.Length == 0 || file[^1].End > TimeSpan.FromSeconds(pcm.Length / 16000d + 4))
                throw new Exception("Invalid offline segmentation");
            var conversation = new Conversation(model, args[2]);
            var segments = conversation.Push(pcm).Concat(conversation.Finish()).ToArray();
            if (segments.Length == 0 || conversation.Finish().Count != 0) throw new Exception("Invalid segments");
        }
        ParallelTests.Run(args[0], pcm);
        BeamTests.Run(args[0], pcm);
        PrepackTests.Run(args[0], pcm);
        HardwareTests.Run(args[0], pcm);
        if (args.Length > 3) ModelTests.Run(args[3], pcm, offline);
        Console.WriteLine("Offline, intermediate streaming text, packet invariance and flush passed.");
    }
}
