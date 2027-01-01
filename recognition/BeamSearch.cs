// Adapted from TinyASR model.rs beam_tdt and beam_rnnt, Apache-2.0.
using System.Runtime.InteropServices;
using static System.MathF;

namespace TinyAsr;

internal sealed partial class Decoder
{
    private static void Normalize(Span<float> logits)
    {
        float max = float.NegativeInfinity, sum = 0;
        foreach (float x in logits) max = Max(max, x);
        foreach (float x in logits)
            if (!float.IsNegativeInfinity(x)) sum += Exp(x - max);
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

    // Stable partial selection. Equal scores retain the insertion order used
    // by the original OrderByDescending(...).Take(width).
    static Span<Path> Select(List<Path> paths, int width)
    {
        var all = CollectionsMarshal.AsSpan(paths);
        int count = Math.Min(width, all.Length);
        for (int i = 0; i < count; i++)
        {
            int best = i;
            for (int j = i + 1; j < all.Length; j++)
                if (all[j].Score > all[best].Score) best = j;
            if (i == best) continue;
            var path = all[best];
            all[i..best].CopyTo(all[(i + 1)..]);
            all[i] = path;
        }
        return all[..count];
    }

    float[] Joint(Tensor ep, int frame, ReadOnlySpan<Path> paths, BeamWorkspace cache)
    {
        int length = pred.Length;
        var joint = w.Rent(length * paths.Length);
        for (int index = 0; index < paths.Length; index++)
        {
            var state = cache.Get(paths[index]);
            for (int j = 0; j < length; j++)
                joint[index * length + j] = Tanh(ep[frame * length + j] + state.pred[j]);
        }
        return joint;
    }

    // Excluded tokens contribute exactly zero to the normalizer. Preserve
    // vocabulary order for the remaining sum, including ties in the top K.
    static float Offset(ReadOnlySpan<float> tokens, ReadOnlySpan<int> allowed)
    {
        float max = float.NegativeInfinity;
        foreach (int id in allowed)
            if (tokens[id] > max) max = tokens[id];
        float sum = 0;
        foreach (int id in allowed) sum += Exp(tokens[id] - max);
        return max + Log(sum);
    }

    List<Path> Rnnt(Tensor ep, int width, ContextGraph? graph, BeamWorkspace cache)
    {
        var active = cache.Even;
        var next = cache.Odd;
        active.Add(default);
        Span<Candidate> top = stackalloc Candidate[width];
        for (int i = 0; i < ep.Length / pred.Length; i++)
        {
            int count = 0;
            cache.Compact(0, 0, active);
            var joint = Joint(ep, i, CollectionsMarshal.AsSpan(active), cache);
            var batch = w.Linear("joiner.output_linear", joint, lang);
            w.Return(joint);
            for (int index = 0; index < active.Count; index++)
            {
                var path = active[index];
                var tokens = batch.AsSpan(index * w.Pieces.Length, w.Pieces.Length);
                float offset = Offset(tokens, cache.Allowed);
                foreach (int id in cache.Allowed)
                {
                    var (state, bonus) = graph?.Step(path.Context, id) ?? default;
                    Insert(top, ref count, new(path.Score + (tokens[id] - offset) + bonus, id, index, state));
                }
            }
            w.Return(batch);
            next.Clear();
            foreach (var (score, id, index, state) in top[..count])
                cache.Append(next, active[index], id, i, score, state);
            (active, next) = (next, active);
        }
        return active;
    }

    internal string Search(Tensor encoded, int width, ContextGraph? context = null, bool assessTurn = false)
    {
        var ep = w.Project("joiner.encoder_proj", encoded);
        var cache = w.Beam;
        cache.Begin(this, w.HasDuration ? ep.Length / pred.Length + 1 : 0);
        var finished = w.HasDuration ? Tdt(ep, width, context, cache) : Rnnt(ep, width, context, cache);
        w.Return(ep);
        cache.Collect(finished, context, emissions);
        if (assessTurn && w.HasTurnHead) TurnProbability = ScoreTurn(encoded);
        w.Return(encoded);
        foreach (var (token, _) in emissions) text.Append(w.Pieces[token].Replace('▁', ' '));
        return Text;
    }

    List<Path> Tdt(Tensor ep, int width, ContextGraph? context, BeamWorkspace cache)
    {
        int t = ep.Length / pred.Length;
        cache.Bucket(0).Add(default);
        Span<Candidate> top = stackalloc Candidate[width];
        Span<Candidate> candidates = stackalloc Candidate[width];
        for (int i = 0; i < t; i++)
        {
            cache.Compact(i, Math.Min(t, i + cache.Reach));
            var current = cache.Bucket(i);
            for (int round = 0; round <= 5 && current.Count > 0; round++)
            {
                var stay = (round & 1) == 0 ? cache.Even : cache.Odd;
                stay.Clear();
                var paths = Select(current, width);
                var joint = Joint(ep, i, paths, cache);
                var batch = w.Linear("joiner.output_linear", joint, lang);
                var durations = w.Linear("joiner.duration_linear", joint);
                w.Return(joint);
                int reach = cache.Reach = durations.Length / paths.Length;
                for (int index = 0; index < paths.Length; index++)
                {
                    var path = paths[index];
                    var tokens = batch.AsSpan(index * w.Pieces.Length, w.Pieces.Length);
                    float offset = Offset(tokens, cache.Allowed);
                    var duration = durations.AsSpan(index * reach, reach);
                    Normalize(duration);
                    int topCount = 0, pairCount = 0;
                    foreach (int id in cache.Allowed)
                    {
                        float score = tokens[id] - offset;
                        if (context == null)
                        {
                            if (topCount < width || score > top[^1].Score)
                                Insert(top, ref topCount, new(score, id, 0, 0));
                        }
                        else
                        {
                            var (next, delta) = context.Step(path.Context, id);
                            Insert(top, ref topCount, new(score + delta, id, 0, next));
                        }
                    }
                    foreach (var token in top[..topCount])
                        for (int d = token.Id == 0 ? 1 : 0; d < duration.Length; d++)
                            Insert(candidates, ref pairCount, new(path.Score + token.Score + duration[d], token.Id, d, token.Context));
                    foreach (var (score, id, d, nextState) in candidates[..pairCount])
                    {
                        var dest = d == 0 && round < 5 ? stay : cache.Bucket(Math.Min(t, i + Math.Max(1, d)));
                        cache.Append(dest, path, id, i, score, nextState);
                    }
                }
                w.Return(batch);
                w.Return(durations);
                current = stay;
            }
        }
        return cache.Bucket(t);
    }
}
