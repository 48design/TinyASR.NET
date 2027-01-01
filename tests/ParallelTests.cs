using TinyAsr;

internal static class ParallelTests
{
    internal static void Run(string modelPath, float[] pcm)
    {
        var clip = pcm.AsSpan(0, Math.Min(pcm.Length, 48_000));
        string baseline;
        Word[] streamed;
        using (var single = new Recognizer(modelPath))
        {
            baseline = single.Transcribe(clip);
            var session = single.StartStream();
            session.Push(clip);
            session.Finish();
            streamed = session.GetWords();
        }

        int calls = 0;
        Action<int>? expired = null;
        ParallelFor schedule = (count, run) =>
        {
            if (count is < 2 or > 3) throw new Exception("Invalid task count.");
            calls++;
            expired = run;
            Parallel.For(0, count, i => run(count - 1 - i));
        };
        using var model = new Recognizer(modelPath, "de", 3, (n, run) => schedule(n, run));
        if (model.Transcribe(clip) != baseline || calls == 0) throw new Exception("Parallel transcript mismatch.");
        ExpectRejection(() => expired!(0));
        calls = 0;
        var parallel = model.StartStream();
        parallel.Push(clip);
        parallel.Finish();
        if (calls == 0 || !streamed.SequenceEqual(parallel.GetWords())) throw new Exception("Parallel stream mismatch.");

        schedule = (_, run) => run(0);
        ExpectRejection(() => model.Transcribe(pcm.AsSpan(0, Math.Min(pcm.Length, 48_000))));
        schedule = (_, run) => { run(0); run(0); };
        ExpectRejection(() => model.Transcribe(pcm.AsSpan(0, Math.Min(pcm.Length, 48_000))));
        schedule = (n, run) => run(n);
        ExpectRejection(() => model.Transcribe(pcm.AsSpan(0, Math.Min(pcm.Length, 48_000))));
        Console.WriteLine("Host-scheduled inference, streaming timing and scheduler validation passed.");
    }

    static void ExpectRejection(Action invalid)
    {
        try { invalid(); }
        catch (InvalidOperationException) { return; }
        throw new Exception("Invalid scheduler callback accepted.");
    }
}
