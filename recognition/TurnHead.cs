// Adapted from dkaraush/tinyasr model.rs (Head::prob and Model::head_on), Apache-2.0.
using static System.MathF;

namespace TinyAsr;

internal sealed partial class Weights
{
    internal bool HasTurnHead => shapes.ContainsKey("eou_head.e.0.weight");
}

internal sealed partial class Decoder
{
    const int TurnFrames = 50;
    internal float? TurnProbability { get; private set; }

    // Rebuild the pre-joiner state without end-of-utterance tokens, including
    // the initial blank even when greedy decoding produced no text.
    private Decoder(Decoder source, float[] output)
    {
        w = source.w;
        lang = source.lang;
        Advance(0, output);
        foreach (var (token, _) in source.emissions) Advance(token, output);
    }

    private float ScoreTurn(float[] encoded)
    {
        int width = w.Config.GetValueOrDefault("decoder_dim", 512);
        int frames = Math.Min(TurnFrames, encoded.Length / 512);
        var tail = w.Rent(frames * 512);
        encoded.AsSpan(encoded.Length - tail.Length).CopyTo(tail);
        var hidden = w.Linear("eou_head.e.0", tail);
        w.Return(tail);
        Gelu(hidden);
        int dim = hidden.Length / frames;
        var positions = w["eou_head.pos"];
        if (positions.Length != TurnFrames * dim) throw new InvalidDataException("Invalid turn position table.");
        int offset = (TurnFrames - frames) * dim;
        for (int i = 0; i < hidden.Length; i++) hidden[i] += positions[offset + i];

        var scores = w.Linear("eou_head.att", hidden);
        if (scores.Length != frames) throw new InvalidDataException("Invalid turn attention projection.");
        float max = scores.Max(), sum = 0;
        for (int i = 0; i < frames; i++) sum += scores[i] = Exp(scores[i] - max);

        var state = w.Rent(width);
        _ = new Decoder(this, state);
        var predicted = w.Linear("eou_head.d.0", state);
        w.Return(state);
        Gelu(predicted);

        var combined = w.Rent(2 * dim + predicted.Length, clear: true);
        for (int i = 0; i < frames; i++)
        {
            float weight = scores[i] / sum;
            for (int j = 0; j < dim; j++) combined[j] += weight * hidden[i * dim + j];
        }
        hidden.AsSpan(hidden.Length - dim).CopyTo(combined.AsSpan(dim));
        predicted.CopyTo(combined, 2 * dim);
        w.Return(scores);
        w.Return(hidden);
        w.Return(predicted);
        var intermediate = w.Linear("eou_head.out.0", combined);
        w.Return(combined);
        Gelu(intermediate);
        var logits = w.Linear("eou_head.out.2", intermediate);
        w.Return(intermediate);
        float probability = Sig(logits[0]);
        w.Return(logits);
        return probability;
    }

    private static void Gelu(Span<float> values)
    {
        // Abramowitz & Stegun 7.1.26, matching upstream's erf approximation.
        foreach (ref float v in values)
        {
            float x = v * .7071067811865475f;
            float t = 1 / (1 + .3275911f * Abs(x));
            float erf = 1 - (((((1.0614054f * t - 1.4531521f) * t) + 1.4214137f) * t - .28449674f) * t + .2548296f) * t * Exp(-x * x);
            v = .5f * v * (1 + (x < 0 ? -erf : erf));
        }
    }
}
