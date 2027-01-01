// Adapted from dkaraush/tinyasr text.rs under Apache-2.0.
using System.Text;

namespace TinyAsr;

internal static class WritingUnits
{
    static bool Khmer(int c) => c is >= 0x1780 and <= 0x17FF;
    static bool Latin(Rune c) => c.IsAscii && Rune.IsLetterOrDigit(c) || Rune.IsLetter(c) && !Khmer(c.Value);
    static bool Wide(Rune c) => c.Value >= 0x2E80 && Rune.IsLetter(c);
    static bool Run(Rune c) => Rune.IsLetterOrDigit(c) && !Wide(c);
    static bool Opening(int c) => c is '«' or '“' or '「' or '『' or '《' or '(' or '（' or '"';
    static bool InsideRun(int c) => c is '.' or ',' or ':' or '\'' or '-';

    static bool Boundary(Rune previous, Rune current, bool khmer)
    {
        int p = previous.Value, c = current.Value;
        if (!khmer)
            return !Opening(p) && (Wide(current) || Opening(c) || Run(current) && !Run(previous) && !InsideRun(p) && p != '%');
        return p != 0x17D2 && (c is >= 0x1780 and <= 0x17B3 or '«' or '(' or '"' or '“' ||
            Latin(current) && !Latin(previous) && !InsideRun(p));
    }

    internal static List<(int Start, int End)>? Split(Rune[] chars, string units)
    {
        bool khmer = units == "khmer";
        if (khmer ? !chars.Any(c => Khmer(c.Value)) : units != "char" || !chars.Any(Wide)) return null;
        List<(int Start, int End)> clusters = [];
        for (int start = 0, i = 1; i <= chars.Length; i++)
            if (i == chars.Length || Boundary(chars[i - 1], chars[i], khmer))
            {
                clusters.Add((start, i));
                start = i;
            }
        if (!khmer) return clusters;

        bool Has(int i, int code)
        {
            var (start, end) = clusters[i];
            for (int j = start; j < end; j++) if (chars[j].Value == code) return true;
            return false;
        }
        bool Bare(int i)
        {
            var (start, end) = clusters[i];
            if (chars[start].Value is < 0x1780 or > 0x17A2) return false;
            for (int j = start + 1; j < end; j++)
                if (chars[j].Value is not (>= 0x17C9 and <= 0x17D1 or 0x17D3 or 0x17DD)) return false;
            return true;
        }

        // Join bare final consonants from right to left, respecting coeng and bantoc.
        var final = new bool[clusters.Count];
        var removed = new bool[clusters.Count];
        for (int i = 0; i < clusters.Count; i++) final[i] = Has(i, 0x17CB);
        for (int i = clusters.Count - 1; i > 0; i--)
        {
            bool beforeSubscript = i + 1 < clusters.Count && !removed[i + 1] && Has(i + 1, 0x17D2);
            if (beforeSubscript && Bare(i - 1) && !Has(i, 0x17CB)) continue;
            int previous = chars[clusters[i - 1].End - 1].Value;
            if (!Bare(i) || final[i - 1] || !Khmer(previous) || previous is >= 0x17D4 and <= 0x17DC) continue;
            clusters[i - 1] = (clusters[i - 1].Start, clusters[i].End);
            final[i - 1] = removed[i] = true;
        }
        return clusters.Where((_, i) => !removed[i]).ToList();
    }
}
