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

    private sealed record Path(Decoder State, string Tokens, int Pending, float Score, int Context = 0);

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
        float[] joint = new float[pred.Length];
        for (int i = 0; i < ep.Length / joint.Length; i++)
        {
            int count = 0;
            for (int index = 0; index < active.Count; index++)
            {
                var path = active[index];
                states[index] = path.Pending == 0 ? path.State : new Decoder(path.State, path.Pending);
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
                var prefix = active[index].Tokens;
                Merge(next, new(states[index], id == 0 ? prefix : prefix + (char)id, id, score, state));
            }
            (active, next) = (next, active);
        }
        return active;
    }

    internal string Search(float[] encoded, int width, ContextGraph? context = null)
    {
        var ep = w.Linear("joiner.encoder_proj", encoded);
        var finished = w.HasDuration ? Tdt(ep, width, context) : Rnnt(ep, width, context);
        w.Return(ep);
        w.Return(encoded);
        var best = finished.MaxBy(p => p.Score + (context?.Finish(p.Context) ?? 0))!;
        return string.Concat(best.Tokens.Where(id => id != 12).Select(id => w.Pieces[id])).Replace('▁', ' ').Trim();
    }

    List<Path> Tdt(float[] ep, int width, ContextGraph? context)
    {
        int t = ep.Length / pred.Length;
        var buckets = new List<Path>[t + 1];
        for (int i = 0; i <= t; i++) buckets[i] = [];
        buckets[0].Add(new(this, "", 0, 0));
        Span<Candidate> top = stackalloc Candidate[width];
        Span<Candidate> candidates = stackalloc Candidate[width];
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
                    var state = path.Pending == 0 ? path.State : new Decoder(path.State, path.Pending);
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
                        Merge(dest, new(state, id == 0 ? path.Tokens : path.Tokens + (char)id, id, score, nextState));
                    }
                }
                current = stay;
            }
        }
        return buckets[t];
    }
}
