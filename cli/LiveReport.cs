using static GermanWer;
using System.Globalization;

static partial class SpeechReport
{
    readonly record struct LiveMeasurement(long Time, long Finish, long Push, long Bytes, int Errors, int Count);

    static void ReportLive(IEnumerator<string> rows, string? references)
    {
        bool raw = rows.Current.EndsWith("\ttext", StringComparison.Ordinal);
        if (!raw && references != null) throw new InvalidDataException("Use references with raw LiveBench output.");
        var expected = references == null ? null : File.ReadLines(references).Select(Words).ToArray();
        var data = new Dictionary<(int Round, int Clip, string Engine), LiveMeasurement>();
        int rounds = 0, clips = 0;
        while (rows.MoveNext())
        {
            var fields = rows.Current.Split('\t', raw ? 10 : 11);
            if (fields.Length != (raw ? 10 : 11)) throw new InvalidDataException("Malformed live row.");
            int Number(int index) => int.Parse(fields[index], NumberStyles.None, CultureInfo.InvariantCulture);
            long Time(int index) => long.Parse(fields[index], NumberStyles.None, CultureInfo.InvariantCulture);
            int round = Number(0), clip = Number(1);
            if (round == 0) continue;
            if (expected != null && clip >= expected.Length) throw new InvalidDataException("Missing reference.");
            string engine = fields[2];
            int words = raw ? expected?[clip].Length ?? 0 : Number(10);
            int edits = !raw ? Number(9) : expected == null ? 0 : Distance(expected[clip], Words(fields[9]));
            long bytes = engine == "rust" ? 0 : Time(8);
            if (engine is not ("rust" or "csharp") || Time(3) == 0 ||
                !data.TryAdd((round, clip, engine), new(Time(3), Time(4), Time(5), bytes, edits, words)))
                throw new InvalidDataException("Invalid or duplicate live measurement.");
            rounds = Math.Max(rounds, round);
            clips = Math.Max(clips, checked(clip + 1));
        }
        bool paired = data.Keys.Any(k => k.Engine == "rust");
        if (data.Count == 0 || data.Count != checked(rounds * clips * (paired ? 2 : 1)) ||
            expected != null && expected.Length != clips)
            throw new InvalidDataException("Incomplete live measurements or mismatched references.");
        long total = 0;
        foreach (string engine in paired ? new[] { "csharp", "rust" } : ["csharp"])
        {
            var items = data.Where(x => x.Key.Engine == engine).Select(x => x.Value).ToArray();
            double MedianMs(Func<LiveMeasurement, long> selector)
            {
                var a = items.Select(selector).Order().ToArray();
                return (a[(a.Length - 1) / 2] + (double)a[a.Length / 2]) / 2000;
            }
            long time = items.Sum(x => x.Time);
            int errors = items.Sum(x => x.Errors), words = items.Sum(x => x.Count);
            Console.WriteLine(FormattableString.Invariant(
                $"{engine} {items.Length} samples, {time / 1e6:F3} s, median Finish {MedianMs(x => x.Finish):F2} ms, median Push p95 {MedianMs(x => x.Push):F2} ms"));
            if (words > 0) Console.WriteLine(FormattableString.Invariant($"  WER {100d * errors / words:F2}% ({errors}/{words})"));
            if (engine == "csharp")
            {
                total = time;
                Console.WriteLine($"  {items.Sum(x => x.Bytes)} managed bytes");
            }
            else Console.WriteLine(FormattableString.Invariant($"  C# relative throughput {(double)time / total:F3}×"));
        }
    }
}
