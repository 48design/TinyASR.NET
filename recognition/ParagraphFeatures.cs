// Adapted from dkaraush/tinyasr tinypar.rs, Apache-2.0.
using System.Text;

namespace TinyAsr;

public sealed partial class ParagraphModel
{
    static bool Cjk(Rune r) => r.Value is >= 0x3040 and <= 0x30FF or >= 0x3400 and <= 0x4DBF
        or >= 0x4E00 and <= 0x9FFF or >= 0xAC00 and <= 0xD7AF;

    static string Text(ReadOnlySpan<Rune> chars)
    {
        var builder = new StringBuilder(chars.Length);
        foreach (Rune r in chars) builder.Append(r);
        return builder.ToString();
    }

    static HashSet<string> Ngrams(string sentence)
    {
        var chars = sentence.Trim().ToLowerInvariant().EnumerateRunes().Take(220).ToArray();
        int n = Math.Min(chars.Length, chars.Any(Cjk) ? 2 : 4);
        HashSet<string> result = [];
        for (int i = 0; n > 0 && i <= chars.Length - n; i++)
            result.Add(Text(chars.AsSpan(i, n)));
        return result;
    }

    static HashSet<string> Words(string sentence)
    {
        HashSet<string> result = [];
        var builder = new StringBuilder();
        int count = 0;
        foreach (Rune r in (sentence.ToLowerInvariant() + " ").EnumerateRunes())
        {
            if (Rune.IsLetterOrDigit(r) || r.Value == '_') { builder.Append(r); count++; }
            else
            {
                if (count >= 3) result.Add(builder.ToString());
                builder.Clear();
                count = 0;
            }
        }
        return result;
    }

    static float Similarity(HashSet<string> a, HashSet<string> b)
    {
        if (a.Count == 0 || b.Count == 0) return 0;
        int common = 0;
        foreach (string item in a) if (b.Contains(item)) common++;
        return (float)common / (a.Count + b.Count - common);
    }

    void Embed(ReadOnlySpan<Rune> chars, Span<float> dst)
    {
        var tokens = (" " + Text(chars).Trim().ToLowerInvariant() + " ").EnumerateRunes().ToArray();
        int size = Math.Min(tokens.Length, tokens.Any(Cjk) ? 2 : 3);
        int count = tokens.Length - size + 1;
        Span<byte> bytes = stackalloc byte[4];
        var table = tensors["emb.weight"];
        for (int i = 0; i < count; i++)
        {
            uint hash = 2166136261;
            for (int j = 0; j < size; j++)
            {
                int length = tokens[i + j].EncodeToUtf8(bytes);
                for (int k = 0; k < length; k++) hash = unchecked((hash ^ bytes[k]) * 16777619);
            }
            int offset = (int)(hash % 8192) * 64;
            for (int d = 0; d < 64; d++) dst[d] += table[offset + d];
        }
        for (int d = 0; d < 64; d++) dst[d] *= 1f / count;
    }

    float[] Features(ReadOnlySpan<string> sentences, string language, ReadOnlySpan<float?> pauses)
    {
        string code = language.Split('-', '_')[0];
        int lang = Math.Max(0, Array.FindIndex(languages, tag => string.Equals(tag, code, StringComparison.OrdinalIgnoreCase)));
        int n = sentences.Length;
        var features = new float[n * 223];
        var sets = new HashSet<string>[n];
        for (int i = 0; i < n; i++) sets[i] = Ngrams(sentences[i]);
        HashSet<string> previous = [];
        for (int i = 0; i < n; i++)
        {
            var s = sentences[i];
            var chars = s.EnumerateRunes().ToArray();
            var dst = features.AsSpan(i * 223, 223);
            Embed(chars.AsSpan(0, Math.Min(24, chars.Length)), dst);
            Embed(chars.AsSpan(0, Math.Min(220, chars.Length)), dst[64..]);
            Embed(chars.AsSpan(Math.Max(0, chars.Length - 20)), dst[128..]);
            var a = dst[192..];
            a[0] = MathF.Log(1 + chars.Length) / 5;
            a[1] = MathF.Log(1 + s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length) / 4;
            if (s.Length > 0)
            {
                a[2] = s[^1] is '?' or '؟' or '？' ? 1 : 0;
                a[3] = s[^1] is '!' or '！' ? 1 : 0;
                a[4] = s[^1] == ':' ? 1 : 0;
                a[5] = s.EndsWith("...", StringComparison.Ordinal) || s[^1] == '…' ? 1 : 0;
                a[6] = s.Any(char.IsAsciiDigit) ? 1 : 0;
                a[7] = s[0] is '"' or '\'' or '«' or '“' or '—' or '-' ? 1 : 0;
            }
            HashSet<string> union = [];
            for (int j = 1; j <= 3; j++)
            {
                if (i >= j) union.UnionWith(sets[i - j]);
                a[7 + j] = Similarity(sets[i], union);
            }
            if (i + 1 < n) a[11] = Similarity(sets[i], sets[i + 1]);
            var words = Words(s);
            a[12] = Similarity(words, previous);
            previous = words;
            if (i > 0 && i < pauses.Length && pauses[i] is float gap)
            {
                a[13] = Math.Clamp(gap, 0, 4) / 4;
                a[14] = 1;
            }
            tensors["lang_emb.weight"].AsSpan(lang * 16, 16).CopyTo(dst[207..]);
        }
        return features;
    }
}
