// Adapted from dkaraush/tinyasr text.rs and model.rs under Apache-2.0.
using System.Text;

namespace TinyAsr;

public sealed partial class Recognizer
{
    /// <summary>Apply the selected model language's punctuation and capitalization to a completed transcript.</summary>
    public string FormatText(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return Writing.For(weights, lang).Format(text);
    }
}

internal sealed record Writing(string Units = "word", string Stop = ".", string Quotes = "", string Ends = "", string Trim = "")
{
    internal static Writing For(Weights w, int lang)
    {
        string prefix = $"lang.{lang}.";
        bool legacyKhmer = !w.Text.ContainsKey($"lang.{lang}") && w.Languages[lang] == "km";
        bool syllables = legacyKhmer || w.Config.GetValueOrDefault(prefix + "syllables") != 0;
        string units = w.Text.GetValueOrDefault(prefix + "units", syllables ? "khmer" : "word");
        if (units is not ("word" or "khmer" or "char"))
            throw new InvalidDataException("Unknown language unit: " + units);
        string stop = w.Text.GetValueOrDefault(prefix + "full_stop", "");
        return new(units, stop.Length == 0 ? legacyKhmer ? "។" : "." : Rune.GetRuneAt(stop, 0).ToString(),
            w.Text.GetValueOrDefault(prefix + "quotes", legacyKhmer ? "“”" : ""),
            w.Text.GetValueOrDefault(prefix + "ends", ""), w.Text.GetValueOrDefault(prefix + "trim", ""));
    }

    internal bool IsEnd(string word)
    {
        int n = word.Length;
        if (n > 0 && word[^1] is '"' or '»') n--;
        return n > 0 && (".?!…។؟".Contains(word[n - 1]) || Ends.Contains(word[n - 1]));
    }

    internal static string Capitalize(string word)
    {
        int offset = 0;
        foreach (Rune rune in word.EnumerateRunes())
        {
            if (Rune.IsNumber(rune)) break;
            if (Rune.IsLetter(rune))
            {
                string upper = rune.Value == 'ß' ? "SS" : Rune.ToUpperInvariant(rune).ToString();
                return string.Concat(word.AsSpan(0, offset), upper, word.AsSpan(offset + rune.Utf16SequenceLength));
            }
            offset += rune.Utf16SequenceLength;
        }
        return word;
    }

    internal static void Balance(string[] words)
    {
        Stack<(int Word, int Offset)> open = new();
        for (int i = 0; i < words.Length; i++)
        {
            string word = words[i];
            if (!word.AsSpan().ContainsAny('«', '»')) continue;
            int first = word.Length, end = 0, pos = 0;
            foreach (var rune in word.EnumerateRunes())
            {
                if (Rune.IsLetterOrDigit(rune))
                {
                    first = Math.Min(first, pos);
                    end = pos + rune.Utf16SequenceLength;
                }
                pos += rune.Utf16SequenceLength;
            }

            var result = new StringBuilder(word.Length);
            for (int j = 0; j < word.Length; j++)
            {
                char c = word[j];
                if (c is '«' or '»')
                {
                    if (j >= end) c = '»';
                    else if (j < first) c = '«';
                    if (c == '«') open.Push((i, result.Length));
                    else if (!open.TryPop(out _)) continue;
                }
                result.Append(c);
            }
            words[i] = result.ToString();
        }
        while (open.TryPop(out var quote)) words[quote.Word] = words[quote.Word].Remove(quote.Offset, 1);
    }

    internal string Format(string text)
    {
        string[] words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        Balance(words);
        bool start = true;
        var output = new StringBuilder();
        foreach (var word in words)
        {
            if (word.Length == 0) continue;
            if (output.Length != 0) output.Append(' ');
            output.Append(start ? Capitalize(word) : word);
            start = IsEnd(word);
        }
        if (!start)
        {
            while (output.Length > 0 && (",;:—–-،؛".Contains(output[^1]) || Trim.Contains(output[^1]))) output.Length--;
            if (output.Length > 0) output.Append(Stop);
        }
        var pair = Quotes.EnumerateRunes().Take(2).ToArray();
        if (pair.Length == 2) output.Replace("«", pair[0].ToString()).Replace("»", pair[1].ToString());
        return output.ToString();
    }
}
