// Adapted from dkaraush/tinyasr text.rs (words and spans), Apache-2.0.
using System.Text;

namespace TinyAsr;

public readonly record struct Word(TimeSpan Start, TimeSpan End, string Text);

internal sealed partial class Decoder
{
    internal Word[] GetWords(long samples)
    {
        List<Word> words = [];
        var buffer = new StringBuilder();
        long first = 0, last = 0, previous = 0;
        TimeSpan Time(long index) => TimeSpan.FromTicks(Math.Min(index * 640, samples) * 625);

        void Commit()
        {
            if (buffer.Length == 0) return;
            // Shift by 320 ms to compensate for the transducer's emission delay.
            long start = Math.Max(previous, first - 8);
            long end = Math.Max(start + 1, last + 1 - 8);
            if (words.Count > 0 && start - previous <= 3)
                words[^1] = words[^1] with { End = Time(start) };
            words.Add(new(Time(start), Time(end), buffer.ToString()));
            previous = end;
            buffer.Clear();
        }

        foreach (var (token, at) in emissions)
        {
            var piece = w.Pieces[token];
            if (piece.StartsWith('▁')) Commit();
            if (buffer.Length == 0) first = last = at;
            foreach (char c in piece)
            {
                if (c == '▁') continue;
                if (char.IsLetterOrDigit(c)) last = at;
                buffer.Append(c);
            }
        }
        Commit();
        return words.ToArray();
    }
}
