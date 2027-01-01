// Adapted from dkaraush/tinyasr context.rs under Apache-2.0.
using System.Text;

namespace TinyAsr;

internal sealed class ContextGraph
{
    internal const float DefaultScore = 1.3f;
    const int MaxPhrases = 32;

    sealed class Node
    {
        internal readonly Dictionary<int, int> Edges = [];
        internal int Failure;
        internal bool Terminal;
        internal float Pending, Output;
    }

    readonly Node[] nodes;
    readonly int[] root;

    internal static ContextGraph? FromPhrases(string[] pieces, bool[] allowed, IEnumerable<string> phrases, float score = DefaultScore) =>
        Build(new Tokenizer(pieces, allowed), phrases, score);

    internal static ContextGraph? FromSources(string[] pieces, bool[] allowed, IEnumerable<(string Text, float Weight)> sources, float score = DefaultScore)
    {
        var encoder = new Tokenizer(pieces, allowed);
        Dictionary<string, (string Display, float Rank)> best = new(StringComparer.OrdinalIgnoreCase);
        void Keep(string word, float rank)
        {
            if (!best.TryGetValue(word, out var old) || rank > old.Rank) best[word] = (word, rank);
        }

        foreach (var (text, weight) in sources)
        {
            if (string.IsNullOrWhiteSpace(text) || !float.IsFinite(weight) || weight <= 0) continue;
            bool title = weight >= 1.8f, sentenceStart = true;
            string? previous = null;
            int previousCount = 0;
            foreach (string raw in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            {
                bool mid = !sentenceStart;
                sentenceStart = raw[^1] is '.' or '!' or '?' or '…';
                var word = Clean(raw);
                if (!Pronounceable(word, mid, out var flags) || encoder.Word(word.ToLowerInvariant()) is not { } ids)
                {
                    previous = null;
                    continue;
                }

                int count = ids.Length;
                if (count is >= 2 and <= 8 || count == 1 && title && (flags.Camel || flags.Acronym))
                {
                    float rank = ids.Sum() / (float)(count * encoder.Vocabulary);
                    float casing = (flags.Camel ? 1.5f : 0) + (flags.MidCap ? 1f : 0) + (flags.Acronym ? 1.2f : 0);
                    Keep(word, weight * (count + rank + casing));
                }
                if (title && count <= 6)
                {
                    int length = previousCount + count;
                    if (previous != null && length is >= 3 and <= 9)
                        Keep(previous + " " + word, weight * (length + 1.5f));
                    previous = word;
                    previousCount = count;
                }
                else previous = null;
            }
        }
        var phrases = best.Values.OrderByDescending(x => x.Rank).Take(MaxPhrases).Select(x => x.Display);
        return Build(encoder, phrases, score);
    }

    static string Clean(string raw)
    {
        int start = 0, end = raw.Length;
        while (start < end && "@#([{\"'«“—–-".Contains(raw[start])) start++;
        while (end > start)
        {
            Rune.DecodeLastFromUtf16(raw.AsSpan(start, end - start), out var rune, out int consumed);
            if (Rune.IsLetterOrDigit(rune)) break;
            end -= consumed;
        }
        return raw[start..end];
    }

    static bool Pronounceable(string word, bool mid, out (bool Camel, bool MidCap, bool Acronym) flags)
    {
        flags = default;
        int length = 0, letters = 0, digits = 0;
        bool firstUpper = false, lower = false, internalUpper = false, camel = false, upper = true;
        foreach (var c in word.EnumerateRunes())
        {
            if (++length > 32) return false;
            if (length == 1) firstUpper = upper = Rune.IsUpper(c);
            if (Rune.IsLetter(c))
            {
                letters++;
                if (Rune.IsUpper(c))
                {
                    internalUpper |= length > 1;
                    camel |= lower;
                }
                else
                {
                    upper = false;
                    lower |= Rune.IsLower(c);
                }
            }
            else if (Rune.IsNumber(c)) digits++;
            else if (c.Value is not ('-' or '\'' or '’')) return false;
        }
        flags = (camel || firstUpper && lower && internalUpper, mid && firstUpper && lower, upper && letters is >= 3 and <= 6);
        return length >= 3 && letters >= 2 && digits <= 2;
    }

    static ContextGraph? Build(Tokenizer encoder, IEnumerable<string> phrases, float score)
    {
        List<Node> trie = [new()];
        foreach (var phrase in phrases.Take(2 * MaxPhrases))
        {
            if (string.IsNullOrWhiteSpace(phrase)) continue;
            foreach (var variant in Variants(phrase.Trim()))
            {
                if (encoder.Encode(variant) is not { Length: >= 2 and <= 12 } ids) continue;
                int state = 0;
                foreach (int id in ids)
                {
                    if (trie[state].Edges.TryAdd(id, trie.Count)) trie.Add(new());
                    state = trie[state].Edges[id];
                }
                trie[state].Terminal = true;
            }
        }
        if (trie.Count == 1) return null;
        return new(trie.ToArray(), encoder.Vocabulary, score > 0 && float.IsFinite(score) ? score : DefaultScore);
    }

    static IEnumerable<string> Variants(string phrase)
    {
        yield return phrase;
        string lower = phrase.ToLowerInvariant();
        if (lower != phrase) yield return lower;
        var title = new StringBuilder(lower.Length);
        bool first = true;
        foreach (var rune in lower.EnumerateRunes())
        {
            if (first && rune.Value == 'ß') title.Append("SS");
            else title.Append(first ? Rune.ToUpperInvariant(rune) : rune);
            first = Rune.IsWhiteSpace(rune);
        }
        var titled = title.ToString();
        if (titled != phrase && titled != lower) yield return titled;
    }

    ContextGraph(Node[] trie, int vocabulary, float score)
    {
        nodes = trie;
        root = new int[vocabulary];
        foreach (var (id, index) in nodes[0].Edges) root[id] = index;
        Queue<int> queue = new();
        queue.Enqueue(0);
        while (queue.TryDequeue(out int parent))
        {
            var node = nodes[parent];
            foreach (var (id, index) in node.Edges)
            {
                var child = nodes[index];
                if (child.Terminal) child.Output = node.Pending + score;
                else child.Pending = node.Pending + score;
                if (parent != 0) child.Failure = Next(node.Failure, id);
                queue.Enqueue(index);
            }
        }
    }

    int Next(int state, int id)
    {
        while (state != 0)
        {
            if (nodes[state].Edges.TryGetValue(id, out int child)) return child;
            state = nodes[state].Failure;
        }
        return (uint)id < (uint)root.Length ? root[id] : 0;
    }

    // Only completed matches keep their bonus. Failed prefixes and unfinished
    // prefixes at the end of the utterance refund their entire pending score.
    internal (int State, float Delta) Step(int state, int id)
    {
        if ((uint)state >= (uint)nodes.Length) return default;
        if (id == 0) return (state, 0);
        int next = Next(state, id);
        return (next, nodes[next].Pending + nodes[next].Output - nodes[state].Pending);
    }

    internal float Finish(int state) => (uint)state < (uint)nodes.Length ? -nodes[state].Pending : 0;

    sealed class Tokenizer
    {
        readonly string[] pieces;
        readonly Dictionary<char, List<int>> byFirst = [];
        readonly int maxLength;
        internal int Vocabulary => pieces.Length;

        internal Tokenizer(string[] pieces, bool[] allowed)
        {
            this.pieces = pieces;
            for (int id = 1; id < pieces.Length; id++)
            {
                if (id == 12 || id >= allowed.Length || !allowed[id]) continue;
                string piece = pieces[id];
                if (string.IsNullOrEmpty(piece) || piece[0] == '<') continue;
                if (!byFirst.TryGetValue(piece[0], out var ids)) byFirst[piece[0]] = ids = [];
                ids.Add(id);
                maxLength = Math.Max(maxLength, piece.Length);
            }
        }

        internal int[]? Encode(string phrase)
        {
            List<int> result = [];
            foreach (string word in phrase.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            {
                var ids = Word(word);
                if (ids == null || result.Count + ids.Length > 12) return null;
                result.AddRange(ids);
            }
            return result.ToArray();
        }

        // Minimize token count, then the sum of piece IDs (the training-frequency rank).
        internal int[]? Word(string word)
        {
            if (word.Length + 1 > 12L * maxLength) return null;
            string text = "▁" + word;
            var dp = new (int Count, int Sum, int Token)[text.Length + 1];
            for (int i = 0; i < text.Length; i++)
            {
                var entry = dp[i];
                if ((i != 0 && entry.Count == 0) || entry.Count == 12 || !byFirst.TryGetValue(text[i], out var ids)) continue;
                foreach (int id in ids)
                {
                    var p = pieces[id];
                    if (!text.AsSpan(i).StartsWith(p, StringComparison.Ordinal)) continue;
                    ref var next = ref dp[i + p.Length];
                    int count = entry.Count + 1, sum = entry.Sum + id;
                    if (next.Count == 0 || count < next.Count || count == next.Count && sum < next.Sum)
                        next = (count, sum, id);
                }
            }
            if (dp[^1].Count == 0) return null;
            int[] tokens = new int[dp[^1].Count];
            for (int i = tokens.Length - 1, pos = text.Length; i >= 0; i--)
            {
                tokens[i] = dp[pos].Token;
                pos -= pieces[tokens[i]].Length;
            }
            return tokens;
        }
    }
}
