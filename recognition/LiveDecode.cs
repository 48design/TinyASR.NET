// Adapted from dkaraush/tinyasr session.rs, Apache-2.0.
using System.Runtime.InteropServices;
using System.Text;

namespace TinyAsr;

public sealed partial class Recognizer
{
    public sealed partial class LiveSession
    {
        sealed record Piece(string Text, long First, long Last, long End, List<long>? Times)
        {
            public int TokenStart { get; init; }
            public string Key { get; } = string.Concat(Text.ToLowerInvariant().EnumerateRunes().Where(Rune.IsLetterOrDigit));
        }

        List<Piece> open = [], confirmed = [], ends = [], frozen = [];

        List<Piece> ReadTokens(List<(int Token, long Frame)> tokens, List<long>? map = null, int start = 0)
        {
            List<Piece> result = [];
            int tokenStart = start;
            long first = 0, last = 0, end = 0;
            List<long>? times = null;
            var text = new StringBuilder();
            void Save()
            {
                if (text.Length != 0) result.Add(new(text.ToString(), first, last, end, times) { TokenStart = tokenStart });
                text.Clear();
            }
            for (int i = start; i < tokens.Count; i++)
            {
                var (id, frame) = tokens[i];
                if (id == 12) continue;
                string piece = model.weights.Pieces[id];
                if (piece.StartsWith('▁')) Save();
                long at = map == null ? frame : map[(int)Math.Min(frame, map.Count - 1)];
                if (text.Length == 0)
                {
                    first = last = at;
                    tokenStart = i;
                    times = writing.Units == "word" ? null : [];
                }
                end = at;
                foreach (Rune c in piece.EnumerateRunes())
                {
                    if (c.Value == '▁') continue;
                    if (Rune.IsLetterOrDigit(c)) last = at;
                    text.Append(c);
                    times?.Add(at);
                }
            }
            Save();
            return result;
        }

        // Retain a second of leading quiet and both edges of long pauses.
        // Track the original frame for every surviving 40 ms block.
        int Compress(long from)
        {
            var map = frameMap;
            map.Clear();
            int count = 0;
            for (int i = (int)(from - origin); i < voiced.Count;)
            {
                if (voiced[i])
                {
                    count++;
                    map.Add(origin + i++);
                    continue;
                }
                int end = i + 1;
                while (end < voiced.Count && !voiced[end]) end++;
                for (int j = i; j < end; j++)
                    if ((count == 0 ? end - j <= 25 : j - i < 20 || end - j <= 20) ||
                        end == voiced.Count && j - i < 20)
                        map.Add(origin + j);
                i = end;
            }
            return count;
        }

        static bool Near(Piece word, List<Piece> candidates, int tolerance) =>
            candidates.Any(c => Math.Abs(c.End - word.End) < tolerance && c.Key == word.Key);

        void Redecode(bool final)
        {
            if (pos - openStart < 5) return;
            int spoken = Compress(Math.Max(origin, openStart - leftContext));
            var map = frameMap;
            if (map.Count == 0) return;
            var input = cache.Assemble(audio.Window, origin, map);
            int width = options.LowCpu && !final ? 1 : options.BeamWidth;
            double started = Now();
            model.Run(input, width, out var decoder, graph: width == 1 ? null : graph, cache: cache);
            double seconds = Elapsed(started, input.Length);
            if (!skipStream && input.Length >= 16000 && seconds * 16000 > .45 * input.Length)
            {
                skipStream = true;
                ClearTail();
            }
            gap = seconds * FramesPerSecond * (skipStream ? 1.5 : options.LowCpu ? 3 : 2);
            var prior = open;
            open = decoder == null ? [] : ReadTokens(decoder.LiveTokens, map);
            open.RemoveAll(p => p.First < openStart);
            bool wrote = open.Count > 0;
            if (open.Count < prior.Count)
            {
                long first = wrote ? open[0].First : long.MaxValue;
                open.InsertRange(0, prior.Where(p => p.End + 2 < first && (Near(p, confirmed, 13) || !wrote && heard >= 10)));
            }
            if (wrote) heard = spoken;
            confirmed = open.Where(p => Near(p, prior, 13)).ToList();
            var previousEnds = ends;
            ends = open.Where(p => writing.IsEnd(p.Text)).ToList();
            lastBeam = width;
            decodedAt = pos;
            dirty = false;
            observedTokens = streamTokens.Count;

            int split = -1;
            for (int i = open.Count - 2; i >= 0; i--)
            {
                if (!writing.IsEnd(open[i].Text)) continue;
                if (pos - open[i].End < 38 || !Near(open[i], previousEnds, 3)) return;
                split = i;
                break;
            }
            bool forced = split < 0;
            if (forced && map.Count > 500)
            {
                long longest = 0;
                for (int i = 0; i + 1 < open.Count; i++)
                {
                    long duration = open[i + 1].First - open[i].End;
                    if (duration > longest) { longest = duration; split = i; }
                }
            }
            if (split >= 0)
                Freeze(split + 1, (open[split].End + open[split + 1].First + 1) / 2, forced ? 100 : 25);
        }

        void EndSentence()
        {
            if (RequiresFinalPass) Redecode(true);
            open.AddRange(Tail().Where(p => p.First < pos - quiet + 12.5));
            spoke = unfinished = endTurn = false;
            turnStart = pos;
            if (open.Count == 0)
            {
                openStart = pos - 1;
                leftContext = 0;
                Trim();
                return;
            }
            string text = open[^1].Text;
            if (!writing.IsEnd(text)) open[^1] = open[^1] with { Text = Close(text, true) };
            Freeze(open.Count, pos - 1, 0);
        }

        void Freeze(int count, long cut, int context)
        {
            if (count == 0) return;
            var portion = open.GetRange(0, count);
            var words = Present(portion, lastEnd, ended, true);
            if (words.Length > 0)
            {
                lastEnd = (words[^1].End.Ticks + 399999) / 400000;
                if (options.Paragraphs != null) committed.AddRange(words);
                commits++;
                events.Add(new LiveEvent.Commit(words));
            }
            ended = writing.IsEnd(portion[^1].Text);
            frozen = portion.TakeLast(3).ToList();
            open.RemoveRange(0, count);
            openStart = cut;
            leftContext = context;
            Trim();
        }
    }
}
