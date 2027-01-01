using TinyAsr;

internal static class RecordingTests
{
    internal static void Run(Recognizer model, string vadPath, float[] pcm)
    {
        var detector = new SpeechDetector(vadPath);
        using (var silence = model.StartRecording(detector))
        {
            var empty = new float[16000];
            for (int i = 0; i < 32; i++)
                if (silence.Push(empty).Count != 0 || silence.BufferedSamples > 7 * 16000)
                    throw new Exception("Silent recording was not drained.");
            if (silence.Finish().Count != 0 || silence.Duration != TimeSpan.FromSeconds(32))
                throw new Exception("Invalid silent recording duration.");
        }

        using (var cancelled = model.StartRecording(detector))
        {
            try
            {
                cancelled.Push(pcm, new CancellationToken(true));
                throw new Exception("Recording ignored cancellation.");
            }
            catch (OperationCanceledException) { }
        }

        // One utterance followed by a pause and a partial 40 ms frame.
        var audio = new float[pcm.Length + 5 * 16000 + 137];
        pcm.CopyTo(audio, 0);
        var expected = model.TranscribeRecordingWords(audio, detector, 1).SelectMany(p => p.Words).ToArray();
        using var streaming = model.StartRecording(detector, 1);
        List<Word> words = [];
        for (int i = 0; i < audio.Length; i += 701)
            foreach (var piece in streaming.Push(audio.AsSpan(i, Math.Min(701, audio.Length - i))))
                words.AddRange(piece.Words);
        if (words.Count == 0) throw new Exception("No words committed after five seconds of silence.");
        foreach (var piece in streaming.Finish()) words.AddRange(piece.Words);
        if (!words.SequenceEqual(expected)) throw new Exception("Recording output depended on input packet size.");
        if (streaming.Finish().Count != 0 || streaming.Push([0]).Count != 0 || streaming.BufferedSamples != 0 ||
            streaming.Duration != TimeSpan.FromTicks(audio.Length * 625L) || streaming.Position != streaming.Duration)
            throw new Exception("Recording failed final flush or time accounting.");
        TimeSpan end = default;
        foreach (var word in words)
        {
            if (word.Start < end || word.End <= word.Start || word.End > streaming.Duration || word.Text.Length == 0)
                throw new Exception($"Invalid recorded word {word}");
            end = word.End;
        }
        Console.WriteLine("Recording word times, packet invariance, silence draining and cancellation passed.");
    }
}
