using System.Globalization;
using System.Text.RegularExpressions;

static partial class SpeechReport
{
    readonly record struct Key(int Round, string Recording, bool Live, string Engine);

    public static void Print(string path, string? references)
    {
        var times = new Dictionary<Key, long>();
        var texts = new Dictionary<(string Recording, bool Live, string Engine), string>();
        var clips = new List<string>();
        using var rows = File.ReadLines(path).GetEnumerator();
        if (!rows.MoveNext()) throw new InvalidDataException("Empty timing file");
        if (rows.Current.StartsWith("round\tclip\tengine\ttotal_us\t", StringComparison.Ordinal))
        {
            ReportLive(rows, references);
            return;
        }
        bool raw = rows.Current.StartsWith("round\tclip\tengine\tlive\tms\t");
        if (!raw && !rows.Current.StartsWith("round\trecording\tmode\tengine\telapsed_ms\t"))
            throw new InvalidDataException("Expected --compare output or the pooled timing format.");
        while (rows.MoveNext())
        {
            var fields = rows.Current.Split('\t', 7);
            if (fields.Length != (raw ? 7 : 6) || string.IsNullOrWhiteSpace(fields[1]))
                throw new InvalidDataException("Malformed comparison row.");
            int round = int.Parse(fields[0], CultureInfo.InvariantCulture);
            if (round == 0) continue;
            string clip = fields[1], engine = fields[raw ? 2 : 3];
            bool live = raw ? bool.Parse(fields[3]) : fields[2] switch
            {
                "offline" => false, "streaming" => true, _ => throw new InvalidDataException("Unknown mode")
            };
            long ms = long.Parse(fields[4], CultureInfo.InvariantCulture);
            if (round < 1 || ms < 0 || engine is not ("rust" or "csharp") ||
                !times.TryAdd(new(round, clip, live, engine), ms))
                throw new InvalidDataException($"Invalid or duplicate measurement in round {round} for {clip}.");
            if (!clips.Contains(clip)) clips.Add(clip);
            if (raw && !texts.TryAdd((clip, live, engine), fields[6]) && texts[(clip, live, engine)] != fields[6])
                throw new InvalidDataException($"Transcript changed between rounds for {clip}, {engine}, live={live}.");
        }

        if (clips.Count == 0) throw new InvalidDataException("Missing measured rounds.");
        int[] rounds = times.Keys.Select(k => k.Round).Distinct().Order().ToArray();
        if (rounds[^1] != rounds.Length || times.Count != 4L * rounds.Length * clips.Count)
            throw new InvalidDataException("Incomplete paired measurements.");
        string[][]? expected = references == null ? null : File.ReadLines(references).Select(Words).ToArray();
        if (expected != null && (!raw || expected.Length != clips.Count || expected.Sum(x => x.Length) == 0))
            throw new InvalidDataException("Supply raw output and one German reference transcript per clip in input order.");
        Console.WriteLine($"{rounds.Length} measured rounds, {clips.Count} recordings");
        foreach (bool live in new[] { false, true })
        {
            long[] Totals(string engine) => rounds.Select(r => clips.Sum(c => times[new(r, c, live, engine)])).ToArray();
            long[] cs = Totals("csharp"), rust = Totals("rust");
            if (cs.Sum() == 0 || rust.Sum() == 0) throw new InvalidDataException("Insufficient timing resolution.");
            int wins = cs.Zip(rust).Count(pair => pair.First < pair.Second);
            Console.WriteLine(FormattableString.Invariant(
                $"{(live ? "Streaming" : "Offline")}  C# {cs.Sum()} ms  Rust {rust.Sum()} ms  {(double)rust.Sum()/cs.Sum():F3}×  C# faster in {wins}/{rounds.Length}"));
            if (expected == null) continue;
            foreach (string engine in new[] { "csharp", "rust" })
            {
                int errors = clips.Select((c, i) => Distance(expected[i], Words(texts[(c, live, engine)]))).Sum();
                int total = expected.Sum(x => x.Length);
                Console.WriteLine(FormattableString.Invariant($"  {engine}  WER {100d * errors / total:F2}% ({errors}/{total})"));
            }
        }
    }

    static string[] Words(string text) => Regex.Matches(text.ToLowerInvariant(), "[a-zäöüß]+").Select(m => m.Value).ToArray();

    static int Distance(string[] reference, string[] actual)
    {
        int[] row = Enumerable.Range(0, actual.Length + 1).ToArray();
        foreach (string word in reference)
        {
            int diagonal = row[0]++;
            for (int j = 1; j < row.Length; j++)
            {
                int old = row[j];
                row[j] = Math.Min(1 + Math.Min(old, row[j - 1]), diagonal + (word == actual[j - 1] ? 0 : 1));
                diagonal = old;
            }
        }
        return row[^1];
    }
}
