using TinyAsr;

internal static class LiveTests
{
    internal static void Run(Recognizer model, string vadPath, float[] pcm)
    {
        var live = model.StartLive(vadPath, new LiveOptions { BeamWidth = 1, LowCpu = true, DecodeRtf = .25 });
        List<LiveEvent> events = [];
        int length = Math.Min(4 * 16000, pcm.Length);
        for (int i = 0; i < length; i += 701)
            events.AddRange(live.Push(pcm.AsSpan(i, Math.Min(701, length - i))));
        events.AddRange(live.Push(new float[16000 * 4 + 39]));
        events.AddRange(live.Finish());
        if (live.Finish().Length != 0 || live.Push([1]).Length != 0)
            throw new Exception("Closed live session emitted more events");
        if (!events.OfType<LiveEvent.Partial>().Any(p => p.Open.Length + p.Tail.Length > 0))
            throw new Exception("No live text");
        Word[] words = events.OfType<LiveEvent.Commit>().SelectMany(c => c.Words).ToArray();
        if (words.Length == 0) throw new Exception("No committed words");
        TimeSpan end = default;
        foreach (var word in words)
        {
            if (word.Start < end || word.End < word.Start || word.End.TotalSeconds > 8.01)
                throw new Exception($"Invalid time for {word}");
            end = word.End;
        }
        if (events.OfType<LiveEvent.Partial>().Last() is not { Open.Length: 0, Tail.Length: 0 })
            throw new Exception("Stale partial after finish");
        if (events.OfType<LiveEvent.Eou>().Any(e => !float.IsFinite(e.Probability) || e.Probability is < 0 or > 1))
            throw new Exception("Invalid EOU score");
        Word[] Fast(int packet)
        {
            var session = model.StartLive(vadPath, new LiveOptions { FastFinish = true, DecodeRtf = .1 });
            var result = new List<Word>();
            void Collect(LiveEvent[] batch)
            {
                foreach (var e in batch)
                    if (e is LiveEvent.Commit(var ws)) result.AddRange(ws);
            }
            int n = Math.Min(89557, pcm.Length);
            for (int i = 0; i < n; i += packet)
                Collect(session.Push(pcm.AsSpan(i, Math.Min(packet, n - i))));
            Collect(session.Finish());
            if (session.Finish().Length != 0 || result.Count == 0) throw new Exception("Invalid fast finish.");
            for (int i = 0; i < result.Count; i++)
                if (result[i].End < result[i].Start || result[i].End.Ticks > n * 625L ||
                    i > 0 && result[i].Start < result[i - 1].End)
                    throw new Exception("Invalid fast finish timestamps.");
            return result.ToArray();
        }
        if (!Fast(701).SequenceEqual(Fast(1600))) throw new Exception("Packet size affected fast finish.");
        Console.WriteLine($"Live recognition produced {words.Length} committed words and cleared partial text.");
    }
}
