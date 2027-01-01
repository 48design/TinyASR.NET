// Adapted from dkaraush/tinyasr file.rs and text.rs, Apache-2.0.
using System.Text;

namespace TinyAsr;

public sealed partial class Recognizer
{
    public sealed partial class Recording
    {
        readonly record struct GroupedWord(string Text, int FirstToken, int AfterToken, int Start, int End);

        List<GroupedWord> Group(List<(int Token, long Frame)> tokens)
        {
            List<GroupedWord> words = [];
            var text = new StringBuilder();
            int first = 0;
            void Commit(int after)
            {
                if (text.Length != 0 && tokens[first].Frame >= open)
                    words.Add(new(text.ToString(), first, after, (int)tokens[first].Frame, (int)tokens[after - 1].Frame));
                text.Clear();
                first = after;
            }
            for (int i = 0; i < tokens.Count; i++)
            {
                var piece = owner.weights.Pieces[tokens[i].Token];
                if (piece.StartsWith('▁')) Commit(i);
                text.Append(piece.TrimStart('▁'));
            }
            Commit(tokens.Count);
            return words;
        }

        RecordingPiece? Render(List<(int Token, long Frame)> tokens, List<GroupedWord> words, bool? close, int heard)
        {
            int from = (int)Math.Max(0, lastEnd - baseFrame);
            long offset = (baseFrame + from) * Frame;
            if (offset >= total || from >= voiced.Count) return null;
            List<(int Token, long Frame)> selected = [];
            for (int i = words[0].FirstToken; i < words[^1].AfterToken; i++)
                selected.Add((tokens[i].Token, tokens[i].Frame - from));
            var flags = voiced.GetRange(from, voiced.Count - from).ToArray();
            Word[] units = Decoder.TimedWords(owner.weights.Pieces, selected, total - offset, writing.Units, flags);
            if (units.Length == 0) return null;
            string[] labels = units.Select(w => w.Text).ToArray();
            if (close is bool finished && (!finished || !writing.IsEnd(labels[^1])))
            {
                var last = labels[^1];
                while (last.EndsWith(writing.Stop, StringComparison.Ordinal)) last = last[..^writing.Stop.Length];
                last = last.TrimEnd((",;:—–-،؛" + writing.Trim).ToCharArray());
                labels[^1] = last + (finished ? writing.Stop : "...");
            }
            if (ended) labels[0] = Writing.Capitalize(labels[0]);
            ended = writing.IsEnd(labels[^1]);
            Writing.Balance(labels);
            var pair = writing.Quotes.EnumerateRunes().Take(2).ToArray();
            var shift = TimeSpan.FromTicks(offset * 625);
            List<Word> timed = [];
            var text = new StringBuilder();
            for (int i = 0; i < units.Length; i++)
            {
                string label = labels[i];
                if (label.Length == 0) continue;
                if (pair.Length == 2) label = label.Replace("«", pair[0].ToString()).Replace("»", pair[1].ToString());
                var word = units[i] with { Text = label, Start = units[i].Start + shift, End = units[i].End + shift };
                if (word.End <= word.Start) continue;
                if (!word.Join && text.Length != 0) text.Append(' ');
                text.Append(label);
                timed.Add(word);
            }
            if (timed.Count == 0) return null;

            // With a turn-head cut, the final token may have been emitted before the usual 320 ms delay.
            while (heard > 0 && !voiced[heard - 1]) heard--;
            if (heard > 0)
            {
                var final = TimeSpan.FromTicks(Math.Min(total, (baseFrame + heard) * Frame) * 625);
                if (final > timed[^1].End) timed[^1] = timed[^1] with { End = final };
            }
            lastEnd = (timed[^1].End.Ticks + Frame * 625L - 1) / (Frame * 625L);
            return new(timed[0].Start, timed[^1].End, text.ToString(), timed.ToArray());
        }

        long characters;
        bool previousEnded = true;

        void Flush(List<RecordingPiece> output, bool final)
        {
            while (pending.TryPeek(out var piece))
            {
                var state = ParagraphModel.PieceState(piece.Text, characters, previousEnded);
                if (state.Lookahead && !final && pending.Count < 5) break;
                characters = state.Total;
                previousEnded = state.Ended;
                pending.Dequeue();
                string next = state.Lookahead ? string.Join(" ", pending.Take(4).Select(p => p.Text)) : "";
                var formatted = formatter!.Push(piece.Text, next);
                if (!formatted.Contains('\n'))
                {
                    output.Add(piece with { Text = formatted });
                    continue;
                }

                List<Word> words = [];
                int cursor = 0;
                foreach (var original in piece.Words)
                {
                    if (cursor < formatted.Length && formatted[cursor] == ' ') cursor++;
                    int start = cursor;
                    while (cursor < formatted.Length && formatted[cursor] == '\n') cursor++;
                    bool separator = cursor != start;
                    if (separator) words.Add(new(original.Start, original.Start, formatted[start..cursor]) { Join = true });
                    words.Add(original with { Join = separator || original.Join });
                    cursor += original.Text.Length;
                }
                output.Add(piece with { Words = words.ToArray(), Text = formatted });
            }
        }
    }
}

public sealed partial class ParagraphModel
{
    internal static (long Total, bool Ended, bool Lookahead) PieceState(string text, long total, bool ended)
    {
        bool lookahead = false;
        foreach (var sentence in Split(text))
        {
            bool first = total == 0;
            total += sentence.EnumerateRunes().Count();
            if (!first && ended && !Lower(sentence) && total >= 300) lookahead = true;
            ended = End(sentence);
        }
        return (total, ended, lookahead);
    }
}
