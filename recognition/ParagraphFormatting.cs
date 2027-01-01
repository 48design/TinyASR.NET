// Adapted from dkaraush/tinyasr tinypar.rs, Apache-2.0.
using System.Text;

namespace TinyAsr;

public sealed partial class ParagraphModel
{
    static bool Lower(string text)
    {
        foreach (Rune r in text.EnumerateRunes()) if (Rune.IsLetter(r)) return Rune.IsLower(r);
        return false;
    }

    static bool End(string text)
    {
        var t = text.TrimEnd('"', '\'', '»', '”', ')', ']');
        return t.Length > 0 && !t.EndsWith("...", StringComparison.Ordinal) && ".!?。？！؟।॥។៕။።։۔།".Contains(t[^1]);
    }

    static string[] Split(string text)
    {
        string[] words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        List<string> sentences = [];
        for (int first = 0, i = 0; i < words.Length; i++)
            if (i == words.Length - 1 || End(words[i]) && !Lower(words[i + 1]))
            {
                sentences.Add(string.Join(" ", words, first, i - first + 1));
                first = i + 1;
            }
        return sentences.ToArray();
    }

    string Separator(BreakProbabilities p, int sentences, int characters)
    {
        if (p.Line >= lineThreshold && p.Line >= p.Paragraph) return "\n";
        return p.Paragraph >= paragraphThreshold && sentences >= 2 && characters >= 180 ? "\n\n" : " ";
    }

    public string Format(string text, string language = "de")
    {
        string[] lines = Split(text);
        int n = lines.Length;
        var lengths = lines.Select(s => s.EnumerateRunes().Count()).ToArray();
        if (n < 2 || lengths.Sum() < 300) return string.Join(" ", lines);
        var all = new BreakProbabilities[n];
        for (int start = 0; start < n; start += 56)
        {
            var predictions = Predict(lines.AsSpan(start, Math.Min(n - start, 60)), language);
            int skip = start == 0 ? 1 : 4;
            predictions.AsSpan(skip).CopyTo(all.AsSpan(start + skip));
            if (start + predictions.Length == n) break;
        }
        var separators = new string[n];
        int last = 0, chars = lengths[0];
        for (int i = 1; i < n; i++)
        {
            separators[i] = Separator(all[i], i - last, chars);
            if (separators[i] != " ") { last = i; chars = 0; }
            chars += lengths[i];
        }
        last = 0;
        for (int i = 1; i < n; i++)
        {
            if (separators[i] != " ") { last = i; continue; }
            if (i - last < 8) continue;
            int best = last + 3;
            for (int j = best + 1; j <= i; j++) if (all[j].Paragraph > all[best].Paragraph) best = j;
            if (all[best].Paragraph >= .22f)
            {
                separators[best] = "\n\n";
                last = i = best;
            }
        }
        var result = new StringBuilder(lines[0]);
        for (int i = 1; i < n; i++) result.Append(separators[i]).Append(lines[i]);
        return result.ToString();
    }

    public Session StartStream(string language = "de") => new(this, language);

    public sealed class Session
    {
        readonly ParagraphModel model;
        readonly string language;
        readonly List<string> history = [];
        int paragraphSentences, paragraphChars, totalChars;
        bool ended = true;

        internal Session(ParagraphModel model, string language) => (this.model, this.language) = (model, language);

        public string Push(string committedText, string lookahead = "")
        {
            string[] lines = Split(committedText);
            var result = new StringBuilder();
            for (int i = 0; i < lines.Length; i++)
            {
                string s = lines[i];
                int length = s.EnumerateRunes().Count();
                totalChars += length;
                if (history.Count > 0 && (!ended || Lower(s)))
                {
                    history[^1] += " " + s;
                    paragraphChars += length;
                    ended = End(s);
                    result.Append(' ').Append(s);
                    continue;
                }
                ended = End(s);
                if (history.Count >= 44) history.RemoveAt(0);
                history.Add(s);
                string sep = history.Count == 1 ? "" : " ";
                if (history.Count > 1 && totalChars >= 300)
                {
                    string[] context = history.Concat(lines.Skip(i + 1)).Concat(Split(lookahead)).Take(64).ToArray();
                    var p = model.Predict(context, language)[history.Count - 1];
                    sep = model.Separator(p, paragraphSentences, paragraphChars);
                    if (sep == " " && paragraphSentences >= 8 && p.Paragraph >= .22f) sep = "\n\n";
                    if (sep != " ") paragraphSentences = paragraphChars = 0;
                }
                paragraphSentences++;
                paragraphChars += length;
                result.Append(sep).Append(s);
            }
            return result.ToString();
        }
    }
}
