using System.Runtime.InteropServices;
using TinyAsr;

internal static class SpeechTests
{
    internal static void Run(string[] args)
    {
        if (args.Length < 2) throw new ArgumentException("Expected fr-de.tzf.gz and one raw speech recording");
        using var model = new Recognizer(args[0]);
        float[] pcm = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[1]).AsSpan()).ToArray();
        if (model.Transcribe([]) != "") throw new Exception("Unexpected text for empty audio.");
        string offline = model.Transcribe(pcm);
        if (string.IsNullOrWhiteSpace(offline)) throw new Exception("Empty offline result");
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
        if (args.Length > 2)
        {
            var detector = new SpeechDetector(args[2]);
            float a = detector.Probability(new float[512]);
            detector.Reset();
            if (!(a < .5f) || detector.Probability(new float[512]) != a) throw new Exception("Invalid VAD reset");
            var conversation = new Conversation(model, args[2]);
            var segments = conversation.Push(pcm).Concat(conversation.Finish()).ToArray();
            if (segments.Length == 0 || conversation.Finish().Count != 0) throw new Exception("Invalid segments");
        }
        Console.WriteLine("Offline, intermediate streaming text, packet invariance and flush passed.");
    }
}
