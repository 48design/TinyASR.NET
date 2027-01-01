// Adapted from TinyASR model.rs beam_tdt, Apache-2.0.
using static System.MathF;

namespace TinyAsr;

internal sealed partial class Decoder
{
    private Decoder(Decoder source, int id)
    {
        w = source.w;
        lang = source.lang;
        prev = source.prev;
        source.h.CopyTo(h, 0);
        source.cell.CopyTo(cell, 0);
        Advance(id);
    }

    private sealed record Path(Decoder State, string Tokens, int Pending, float Score);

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

    internal string Search(float[] encoded, int width)
    {
        var ep = w.Linear("joiner.encoder_proj", encoded);
        int t = ep.Length / 512;
        var buckets = new List<Path>[t + 1];
        for (int i = 0; i <= t; i++) buckets[i] = [];
        buckets[0].Add(new(this, "", 0, 0));
        float[] joint = new float[512];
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
                    for (int j = 0; j < 512; j++) joint[j] = Tanh(ep[i * 512 + j] + state.pred[j]);
                    var tokens = w.Linear("joiner.output_linear", joint, lang);
                    var duration = w.Linear("joiner.duration_linear", joint);
                    Array.Fill(tokens, float.NegativeInfinity, 32 + (1 - lang) * 1024, 1024);
                    Normalize(tokens);
                    Normalize(duration);
                    var candidates = new List<(float Score, int Id, int Delta)>();
                    foreach (int id in Enumerable.Range(0, tokens.Length).OrderByDescending(j => tokens[j]).Take(width))
                        for (int d = id == 0 ? 1 : 0; d < duration.Length; d++)
                            candidates.Add((path.Score + tokens[id] + duration[d], id, d));
                    w.Return(tokens);
                    w.Return(duration);
                    foreach (var (score, id, d) in candidates.OrderByDescending(c => c.Score).Take(width))
                    {
                        var dest = d == 0 && round < 5 ? stay : buckets[Math.Min(t, i + Math.Max(1, d))];
                        Merge(dest, new(state, id == 0 ? path.Tokens : path.Tokens + (char)id, id, score));
                    }
                }
                current = stay;
            }
        }
        w.Return(ep);
        w.Return(encoded);
        var best = buckets[t].MaxBy(p => p.Score)!;
        return string.Concat(best.Tokens.Select(id => w.Pieces[id])).Replace('▁', ' ').Trim();
    }
}
