using System.Diagnostics;
using System.Globalization;

namespace TinyAsr.Benchmark;

internal sealed record LiveMeasurement(long TotalUs, long FinishUs, long PushP95Us, long PushMaxUs,
    int Partials, long? ManagedBytes, string Text)
{
    internal string ToTsv() => FormattableString.Invariant(
        $"{TotalUs}\t{FinishUs}\t{PushP95Us}\t{PushMaxUs}\t{Partials}\t{ManagedBytes?.ToString(CultureInfo.InvariantCulture) ?? "NA"}\t{Text}");

    internal static LiveMeasurement FromRust(string line)
    {
        var fields = line.Split('\t', 7);
        long Time(int index) => long.Parse(fields[index], NumberStyles.None, CultureInfo.InvariantCulture);
        if (fields.Length != 7 || fields[5] != "NA" || Time(0) == 0 || Time(1) > Time(0) ||
            Time(2) > Time(3) || Time(3) > Time(0))
            throw new InvalidDataException("Malformed Rust timing row.");
        return new(Time(0), Time(1), Time(2), Time(3), checked((int)Time(4)), null, fields[6]);
    }

    internal static LiveMeasurement Measure(Recognizer.LiveSession live, ReadOnlySpan<float> pcm,
        CancellationToken token = default)
    {
        var times = new long[(pcm.Length + 1599) / 1600];
        int partials = 0;
        List<Word> words = [];
        void Accept(LiveEvent[] events)
        {
            foreach (var ev in events)
                switch (ev)
                {
                    case LiveEvent.Commit(var ws): words.AddRange(ws); break;
                    case LiveEvent.Replace(var ws): words = [.. ws]; break;
                    case LiveEvent.Partial(var open, var tail) when open.Length + tail.Length > 0: partials++; break;
                }
        }
        long before = GC.GetAllocatedBytesForCurrentThread();
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < pcm.Length; i += 1600)
        {
            token.ThrowIfCancellationRequested();
            long at = Stopwatch.GetTimestamp();
            var events = live.Push(pcm.Slice(i, Math.Min(1600, pcm.Length - i)));
            times[i/1600] = Stopwatch.GetElapsedTime(at).Ticks / 10;
            Accept(events);
        }
        token.ThrowIfCancellationRequested();
        long t = Stopwatch.GetTimestamp();
        var last = live.Finish();
        long finish = Stopwatch.GetElapsedTime(t).Ticks / 10;
        Accept(last);
        long elapsed = Stopwatch.GetElapsedTime(start).Ticks / 10;
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Array.Sort(times);
        var text = new System.Text.StringBuilder();
        foreach (var word in words)
        {
            if (text.Length != 0 && !word.Join) text.Append(' ');
            text.Append(word.Text);
        }
        return new(elapsed, finish, times[(times.Length * 95 + 99) / 100 - 1], times[^1], partials, allocated, text.ToString());
    }
}
