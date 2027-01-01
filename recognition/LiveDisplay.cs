// Adapted from dkaraush/tinyasr session.rs, Apache-2.0.
using System.Text;

namespace TinyAsr;

public sealed partial class Recognizer
{
    public sealed partial class LiveSession
    {
        bool CanClose(string text) => Language != "km" && (!writing.IsEnd(text) ||
            text.EndsWith(writing.Stop, StringComparison.Ordinal) && !text.EndsWith("...", StringComparison.Ordinal));

        string Close(string text, bool finished)
        {
            while (text.EndsWith(writing.Stop, StringComparison.Ordinal)) text = text[..^writing.Stop.Length];
            return text.TrimEnd((",;:—–-،؛" + writing.Trim).ToCharArray()) + (finished ? writing.Stop : "...");
        }

        readonly List<Piece> parsed = [];
        int parsedTokens, lastWord;

        void InvalidateTail()
        {
            parsed.Clear();
            parsedTokens = lastWord = 0;
        }

        void ClearTail()
        {
            streamTokens.Clear();
            observedTokens = 0;
            InvalidateTail();
        }

        List<Piece> Tail()
        {
            if (streamTokens.Count == 0) return [];
            if (parsedTokens != streamTokens.Count)
            {
                // A new subword can extend the last word. Earlier words are immutable.
                if (parsed.Count > 0) parsed.RemoveAt(parsed.Count - 1);
                parsed.AddRange(ReadTokens(streamTokens, start: lastWord));
                lastWord = parsed.Count > 0 ? parsed[^1].TokenStart : 0;
                parsedTokens = streamTokens.Count;
            }
            var tail = new List<Piece>(parsed);
            long after = open.Count == 0 ? openStart : Math.Max(openStart, open[^1].End + 1);
            tail.RemoveAll(p => p.First < after);
            var prior = open.Count > 0 ? open : frozen;
            if (prior.Count == 0) return tail;
            int k = 0, index = Math.Max(0, prior.Count - 3);
            while (k < tail.Count && tail[k].First < prior[^1].End + 20)
            {
                string key = tail[k].Key;
                int match = prior.FindIndex(index, p => p.Key == key || p.Key.Length > 0 && key.Length >= 2 &&
                    (p.Key.StartsWith(key, StringComparison.Ordinal) || key.StartsWith(p.Key, StringComparison.Ordinal)));
                if (match < 0) break;
                index = match + 1;
                k++;
            }
            tail.RemoveRange(0, k);
            return tail;
        }

        Word[] Present(List<Piece> pieces, long previous, bool capitalize, bool balance)
        {
            if (pieces.Count == 0) return [];
            string[] texts = pieces.Select(p => p.Text).ToArray();
            if (capitalize) texts[0] = Writing.Capitalize(texts[0]);
            if (balance) Writing.Balance(texts);
            var quotes = writing.Quotes.EnumerateRunes().Take(2).ToArray();
            List<Word> words = [];
            bool Silent(long index) => index >= origin && index < pos && !voiced[(int)(index - origin)];
            void Add(string text, long first, long last, bool join)
            {
                long start = Math.Max(previous, first - 8);
                long end = Math.Max(start + 1, last - 7);
                while (end - start > 1 && Silent(start)) start++;
                while (end - start > 1 && Silent(end - 1)) end--;
                if (words.Count != 0 && start - previous <= 3) words[^1] = words[^1] with { End = At(start) };
                if (quotes.Length == 2) text = text.Replace("«", quotes[0].ToString()).Replace("»", quotes[1].ToString());
                words.Add(new(At(start), At(end), text) { Join = join });
                previous = end;
            }
            for (int i = 0; i < texts.Length; i++)
            {
                if (texts[i].Length == 0) continue;
                var source = pieces[i];
                if (source.Times is { Count: > 0 } times &&
                    WritingUnits.Split(texts[i].EnumerateRunes().ToArray(), writing.Units) is { } parts)
                {
                    int offset = 0;
                    foreach (var (a, b) in parts)
                    {
                        int start = offset;
                        for (int c = a; c < b; c++) offset += Rune.GetRuneAt(texts[i], offset).Utf16SequenceLength;
                        Add(texts[i][start..offset], times[Math.Min(a, times.Count - 1)], times[Math.Min(b - 1, times.Count - 1)], a > 0);
                    }
                }
                else Add(texts[i], source.First, source.Last, false);
            }
            return words.ToArray();
        }

        void Display()
        {
            var current = Present(open, lastEnd, ended, false);
            long from = current.Length == 0 ? lastEnd : current[^1].End.Ticks / 400000;
            var tail = Present(Tail(), from, ended && current.Length == 0, false);
            var last = tail.Length == 0 ? current : tail;
            if (unfinished && last.Length > 0 && CanClose(last[^1].Text))
                last[^1] = last[^1] with { Text = Close(last[^1].Text, false) };
            static bool Same(string[]? shown, Word[] words)
            {
                if (shown == null || shown.Length != words.Length) return false;
                for (int i = 0; i < words.Length; i++)
                    if (shown[i] != words[i].Text) return false;
                return true;
            }
            if (Same(shownOpen, current) && Same(shownTail, tail)) return;
            shownOpen = Array.ConvertAll(current, word => word.Text);
            shownTail = Array.ConvertAll(tail, word => word.Text);
            events.Add(new LiveEvent.Partial(current, tail));
        }

        void ReplaceParagraphs()
        {
            if (options.Paragraphs == null || commits < 2) return;
            var raw = new StringBuilder();
            foreach (var word in committed)
            {
                if (raw.Length > 0 && !word.Join) raw.Append(' ');
                raw.Append(word.Text);
            }
            if (raw.ToString().EnumerateRunes().Count(r => !Rune.IsWhiteSpace(r)) < 300) return;
            string formatted = options.Paragraphs.Format(raw.ToString(), Language);
            var words = committed.ToArray();
            int pos = 0;
            for (int i = 0; i < words.Length; i++)
            {
                int start = pos;
                while (pos < formatted.Length && char.IsWhiteSpace(formatted[pos])) pos++;
                if (pos > start && formatted[start] == '\n')
                {
                    words[i] = words[i] with { Join = true, Text = formatted[start..pos] + words[i].Text };
                    pos = start;
                }
                pos += words[i].Text.Length;
            }
            events.Add(new LiveEvent.Replace(words));
        }
    }
}
