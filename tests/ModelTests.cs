using TinyAsr;

internal static class ModelTests
{
    internal static void Run(string directory, ReadOnlySpan<float> pcm, string expected)
    {
        string Model(string name) => Path.Combine(directory, name + ".gz");
        using var id = new LanguageIdentifier(Model("tinylid.bin"));
        using (var german = Recognizer.ForAudio(Model("fr-de.tzf"), id, pcm, threads: 2))
        {
            if (german.Language != "de" || german.Transcribe(pcm) != expected || german.HasTurnHead)
                throw new Exception("Unexpected language, parallel transcript or turn metadata");
            var part = pcm[..Math.Min(64000, pcm.Length)];
            if (german.TranscribeWithPhrases(part, ["edle treue Seele"], 3, 4).Length == 0)
                throw new Exception("Empty biased beam result");
        }

        string[] lines = ["Wir begrüßen Sie.", "Heute geht es um Sprache.", "Vielen Dank fürs Zuhören."];
        var formatter = new ParagraphModel(Model("tinypar.tpar"));
        var result = formatter.Predict(lines);
        if (result.Length != lines.Length || result.Any(p => Math.Abs(p.Space + p.Line + p.Paragraph - 1) > .001f))
            throw new Exception("Invalid paragraph model output");

        var sample = pcm[..Math.Min(48000, pcm.Length)];
        foreach (var (bundle, language, head) in new[]
        {
            ("en-ru-uk", "ru", true), ("en-es-it-pt", "es", true), ("hu-fi-et", "fi", false),
            ("nl-sv-no-da-is-af", "sv", false)
        })
        {
            using var model = new Recognizer(Model(bundle + ".tzf"), language);
            var (text, probability) = model.TranscribeTurn(sample);
            if (text != model.Transcribe(sample) || model.HasTurnHead != head ||
                head != (probability is >= 0 and <= 1)) throw new Exception("Inconsistent turn result");
            if (head) _ = model.TranscribeWithContext(sample, [("Das ist ein Test", 1f)], 2);
            var stream = model.StartStream();
            stream.Push(sample);
            var second = model.StartStream();
            for (int i = 0; i < sample.Length; i += 701)
                second.Push(sample.Slice(i, Math.Min(701, sample.Length - i)));
            if (stream.Finish() != second.Finish()) throw new Exception("Packet size changed the transcript");
            Console.WriteLine($"{bundle} offline and live smoke tests passed");
        }
    }
}
