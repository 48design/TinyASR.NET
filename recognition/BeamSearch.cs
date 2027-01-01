// Adapted from TinyASR model.rs beam_tdt and beam_rnnt, Apache-2.0.
using static System.MathF;

namespace TinyAsr;

internal sealed partial class Decoder
{
    private Decoder(Decoder source, int id)
    {
        w = source.w;
        lang = source.lang;
        prev = source.prev;
        source.context.CopyTo(context, 0);
        source.h.CopyTo(h, 0);
        source.cell.CopyTo(cell, 0);
        Advance(id);
    }

    private sealed record Emission(int Token, int Frame, Emission? Previous);
    private sealed record Path(Decoder State, string Tokens, int Pending, float Score, int Context = 0, Emission? Tail = null)
    {
        public Path Append(Decoder state, int id, int frame, float score, int context) =>
            id == 0 ? new(state, Tokens, 0, score, context, Tail)
                    : new(state, Tokens + (char)id, id, score, context, new(id, frame, Tail));
    }

    // Alignment paths with the same token prefix have identical decoder state.
    // The cache only lives for the current search. Paths keep their own times.
    sealed class StateCache
    {
        readonly Dictionary<string, Decoder> states = new(StringComparer.Ordinal);

        internal Decoder Get(Path path)
        {
            if (path.Pending == 0) return path.State;
            if (states.TryGetValue(path.Tokens, out var state)) return state;
            if (states.Count == 128) states.Clear();
            return states[path.Tokens] = new Decoder(path.State, path.Pending);
        }
    }

    private static void Merge(List<Path> bucket, Path candidate)
    {
        for (int j = 0; j < bucket.Count; j++)
        {
            var p = bucket[j];
            if (p.Tokens != candidate.Tokens) continue;
            float best = Max(p.Score, candidate.Score);
            bucket[j] = p with { Score = best + Log(1 + Exp(Min(p.Score, candidate.Score) - best)) };
            return;
        }
        bucket.Add(candidate);
    }

    private static void Normalize(float[] logits)
    {
        float max = logits.Max(), sum = 0;
        foreach (float x in logits) sum += Exp(x - max);
        float offset = max + Log(sum);
        for (int i = 0; i < logits.Length; i++) logits[i] -= offset;
    }

    readonly record struct Candidate(float Score, int Id, int Delta, int Context);

    static void Insert(Span<Candidate> top, ref int count, Candidate candidate)
    {
        if (count == top.Length && candidate.Score <= top[^1].Score) return;
        int i = Math.Min(count, top.Length - 1);
        while (i > 0 && candidate.Score > top[i - 1].Score)
        {
            top[i] = top[i - 1];
            i--;
        }
        top[i] = candidate;
        if (count < top.Length) count++;
    }

    float[] Joint(float[] ep, int frame, float[] joint, Decoder state)
    {
        for (int j = 0; j < joint.Length; j++) joint[j] = Tanh(ep[frame * joint.Length + j] + state.pred[j]);
        var tokens = w.Linear("joiner.output_linear", joint, lang);
        var allowed = w.Allowed[lang];
        for (int id = 1; id < tokens.Length; id++)
            if (!allowed[id]) tokens[id] = float.NegativeInfinity;
        Normalize(tokens);
        return tokens;
    }

    // Modified RNN-T beam search keeps the best (hypothesis, token) pairs
    // across the entire beam. Each surviving pair advances exactly one frame.
    List<Path> Rnnt(float[] ep, int width, ContextGraph? graph)
    {
        List<Path> active = [new(this, "", 0, 0)], next = [];
        var states = new Decoder[width];
        Span<Candidate> top = stackalloc Candidate[width];
        var cache = new StateCache();
        float[] joint = new float[pred.Length];
        for (int i = 0; i < ep.Length / joint.Length; i++)
        {
            int count = 0;
            for (int index = 0; index < active.Count; index++)
            {
                var path = active[index];
                states[index] = cache.Get(path);
                var tokens = Joint(ep, i, joint, states[index]);
                for (int id = 0; id < tokens.Length; id++)
                {
                    if (float.IsNegativeInfinity(tokens[id])) continue;
                    var (state, bonus) = graph?.Step(path.Context, id) ?? default;
                    Insert(top, ref count, new(path.Score + tokens[id] + bonus, id, index, state));
                }
                w.Return(tokens);
            }
            next.Clear();
            foreach (var (score, id, index, state) in top[..count])
            {
                Merge(next, active[index].Append(states[index], id, i, score, state));
            }
            (active, next) = (next, active);
        }
        return active;
    }

    internal string Search(float[] encoded, int width, ContextGraph? context = null, bool assessTurn = false)
    {
        var ep = w.Linear("joiner.encoder_proj", encoded);
        var finished = w.HasDuration ? Tdt(ep, width, context) : Rnnt(ep, width, context);
        w.Return(ep);
        var best = finished.MaxBy(p => p.Score + (context?.Finish(p.Context) ?? 0))!;
        for (var node = best.Tail; node != null; node = node.Previous)
            if (node.Token != 12) emissions.Add((node.Token, node.Frame));
        emissions.Reverse();
        if (assessTurn && w.HasTurnHead) TurnProbability = ScoreTurn(encoded);
        w.Return(encoded);
        foreach (var (token, _) in emissions) text.Append(w.Pieces[token].Replace('▁', ' '));
        return Text;
    }

    List<Path> Tdt(float[] ep, int width, ContextGraph? context)
    {
        int t = ep.Length / pred.Length;
        var buckets = new List<Path>[t + 1];
        for (int i = 0; i <= t; i++) buckets[i] = [];
        buckets[0].Add(new(this, "", 0, 0));
        Span<Candidate> top = stackalloc Candidate[width];
        Span<Candidate> candidates = stackalloc Candidate[width];
        var cache = new StateCache();
        float[] joint = new float[pred.Length];
        for (int i = 0; i < t; i++)
        {
            var current = buckets[i];
            buckets[i] = [];
            for (int round = 0; round <= 5 && current.Count > 0; round++)
            {
                List<Path> stay = [];
                foreach (var path in current.OrderByDescending(p => p.Score).Take(width))
                {
                    var state = cache.Get(path);
                    var tokens = Joint(ep, i, joint, state);
                    var duration = w.Linear("joiner.duration_linear", joint);
                    Normalize(duration);
                    int topCount = 0, pairCount = 0;
                    for (int id = 0; id < tokens.Length; id++)
                    {
                        if (float.IsNegativeInfinity(tokens[id])) continue;
                        var (next, delta) = context?.Step(path.Context, id) ?? default;
                        Insert(top, ref topCount, new(tokens[id] + delta, id, 0, next));
                    }
                    foreach (var token in top[..topCount])
                        for (int d = token.Id == 0 ? 1 : 0; d < duration.Length; d++)
                            Insert(candidates, ref pairCount, new(path.Score + token.Score + duration[d], token.Id, d, token.Context));
                    w.Return(tokens);
                    w.Return(duration);
                    foreach (var (score, id, d, nextState) in candidates[..pairCount])
                    {
                        var dest = d == 0 && round < 5 ? stay : buckets[Math.Min(t, i + Math.Max(1, d))];
                        Merge(dest, path.Append(state, id, i, score, nextState));
                    }
                }
                current = stay;
            }
        }
        return buckets[t];
    }
}
