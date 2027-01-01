using TinyAsr;
using TinyAsr.Audio;

internal static class BeamTests
{
    internal static void Run(string modelPath, float[] pcm)
    {
        using var w = new Weights(modelPath);
        int lang = Array.IndexOf(w.Languages, "de");
        int frames = Math.Min(400, LogMel.FrameCount(pcm.Length));
        var mel = new LogMel();
        var features = new float[frames * LogMel.Bins];
        for (int i = 0; i < frames; i++) mel.Frame(pcm, i, features.AsSpan(i * LogMel.Bins));
        w.BeginPass(frames);
        var encoded = new Encoder(w, lang, false).Encode(features);
        var graph = ContextGraph.FromPhrases(w.Pieces, w.Allowed[lang], ["edle treue Seele"], 4);

        Decoder Search(int width, ContextGraph? context = null)
        {
            var input = w.Rent(encoded.Length);
            encoded.Span.CopyTo(input);
            var decoder = new Decoder(w, lang);
            decoder.Search(input, width, context);
            return decoder;
        }

        var first = Search(4);
        var expected = first.LiveTokens.ToArray();
        _ = Search(2);
        _ = Search(8, graph);
        _ = Search(4);
        long before = GC.GetAllocatedBytesForCurrentThread();
        var replay = Search(4);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        if (!expected.SequenceEqual(replay.LiveTokens) || !expected.SequenceEqual(first.LiveTokens))
            throw new Exception("Reusing the beam workspace changed tokens or timestamps.");
        if (allocated > 256 * 1024)
            throw new Exception($"Warm beam search allocated {allocated:N0} bytes.");
        Console.WriteLine($"Beam search preserves token IDs and times across width and context changes, {allocated:N0} warm bytes.");
    }
}
