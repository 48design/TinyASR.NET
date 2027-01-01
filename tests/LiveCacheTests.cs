using TinyAsr;
using TinyAsr.Audio;

static class LiveCacheTests
{
    internal static void Run(string path, float[] pcm, SpeechDetector vad)
    {
        var ring = new AudioRing(7);
        ring.Append([1, 2, 3, 4, 5]);
        ring.Advance(4);
        ring.Append([6, 7, 8, 9, 10, 11]);
        if (!ring.Window.SequenceEqual([5f, 6, 7, 8, 9, 10, 11])) throw new Exception("Wrapped PCM changed.");
        ring.Advance(7);
        ring.Append([1, 2, 3]);
        if (!ring.Window.SequenceEqual([1f, 2, 3])) throw new Exception("Stale ring data.");

        var chunk = pcm.AsSpan(0, 512);
        vad.Probability(chunk);
        long bytes = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++) vad.Probability(chunk);
        if (GC.GetAllocatedBytesForCurrentThread() != bytes) throw new Exception("Silero allocated per packet.");
        vad.Reset();

        if (pcm.Length < 100 * 640) return;
        using var w = new Weights(path);
        int lang = Array.IndexOf(w.Languages, "de");
        var cache = new LiveFeatures();
        var mel = new LogMel();
        void Compare(int from, int count, int gap)
        {
            var map = Enumerable.Range(from, count).Where(i => i < 48 || i >= 48 + gap).Select(i => (long)i).ToList();
            var input = cache.Assemble(pcm.AsSpan(from * 640), from, map);
            var expected = new float[input.Length];
            for (int i = 0; i < map.Count; i++)
                pcm.AsSpan((int)map[i] * 640, 640).CopyTo(expected.AsSpan(i * 640));
            if (!input.SequenceEqual(expected)) throw new Exception("Compressed PCM or padding changed.");
            int n = LogMel.FrameCount(input.Length);
            w.BeginPass(n);
            var features = cache.Features(mel, input, n);
            var fresh = new float[n * LogMel.Bins];
            for (int i = 0; i < n; i++) mel.Frame(expected, i, fresh.AsSpan(i * LogMel.Bins));
            if (!features.SequenceEqual(fresh)) throw new Exception("Stale log-mel prefix.");
            var cached = new Encoder(w, lang, false).Encode(features, cache);
            var reference = new Encoder(w, lang, false).Encode(fresh);
            if (!cached.Span.SequenceEqual(reference.Span)) throw new Exception("Stale encoder rows.");
            w.Return(cached);
            w.Return(reference);
        }
        Compare(0, 51, 0);
        Compare(0, 91, 0);
        Compare(0, 99, 14);
        Compare(0, 99, 7);
        Compare(9, 80, 0);
        if (cache.ReusedMelFrames == 0 || cache.ReusedEmbeddingRows == 0) throw new Exception("No cache hits.");
        Console.WriteLine("Wrapped PCM, allocation-free Silero and exact feature reuse across changed pauses passed.");
    }
}
