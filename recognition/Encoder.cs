// Adapted from dkaraush/tinyasr model.rs under Apache-2.0.
using System.Numerics;
using System.Runtime.Intrinsics;
using static System.MathF;

namespace TinyAsr;

internal sealed partial class Encoder(Weights w, int language, bool live)
{
    readonly Dictionary<string, float[]> history = [];
    int left;
    internal static Tensor Swoosh(Tensor x, bool right = false)
    {
        int i = 0;
        if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported)
        {
            var one = Vector512.Create(1f);
            var bias = Vector512.Create(right ? .3132617f : .035f);
            var shift = Vector512.Create(right ? 1f : 4f);
            for (; i <= x.Length - 16; i += 16)
            {
                var value = Vector512.LoadUnsafe(ref x[i]);
                var u = value - shift;
                var t = Vector512.Max(Vector512.Create(-126f), Vector512.Abs(u) * -1.44269504f);
                var e = Vector512.Floor(t);
                var f = t - e;
                var poly = one + f * (Vector512.Create(.6931472f) + f * (Vector512.Create(.2402265f) + f * (Vector512.Create(.05550411f) + f * (Vector512.Create(.009618129f) + f * .001333355f))));
                var a = one + ((Vector512.ConvertToInt32(e) + Vector512.Create(127)) << 23).AsSingle() * poly;
                var n = (a.AsInt32() - Vector512.Create(0x3f3504f3)) >> 23;
                var m = (a.AsInt32() - (n << 23)).AsSingle();
                var s = (m - one) / (m + one);
                var z = s * s;
                var q = Vector512.Create(2f) + z * (Vector512.Create(.6666667f) + z * (Vector512.Create(.4f) + z * (Vector512.Create(.2857143f) + z * (Vector512.Create(.2222222f) + z * .1818182f))));
                var log = Vector512.ConvertToSingle(n) * .69314718f + s * q;
                (Vector512.Max(u, Vector512<float>.Zero) + log - value * .08f - bias).StoreUnsafe(ref x[i]);
            }
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var one = Vector256.Create(1f);
            var bias = Vector256.Create(right ? .3132617f : .035f);
            var shift = Vector256.Create(right ? 1f : 4f);
            for (; i <= x.Length - 8; i += 8)
            {
                var value = Vector256.LoadUnsafe(ref x[i]);
                var u = value - shift;
                var t = Vector256.Max(Vector256.Create(-126f), Vector256.Abs(u) * -1.44269504f);
                var e = Vector256.Floor(t);
                var f = t - e;
                var poly = one + f * (Vector256.Create(.6931472f) + f * (Vector256.Create(.2402265f) + f * (Vector256.Create(.05550411f) + f * (Vector256.Create(.009618129f) + f * .001333355f))));
                var a = one + ((Vector256.ConvertToInt32(e) + Vector256.Create(127)) << 23).AsSingle() * poly;
                var n = (a.AsInt32() - Vector256.Create(0x3f3504f3)) >> 23;
                var m = (a.AsInt32() - (n << 23)).AsSingle();
                var s = (m - one) / (m + one);
                var z = s * s;
                var q = Vector256.Create(2f) + z * (Vector256.Create(.6666667f) + z * (Vector256.Create(.4f) + z * (Vector256.Create(.2857143f) + z * (Vector256.Create(.2222222f) + z * .1818182f))));
                var log = Vector256.ConvertToSingle(n) * .69314718f + s * q;
                (Vector256.Max(u, Vector256<float>.Zero) + log - value * .08f - bias).StoreUnsafe(ref x[i]);
            }
        }
        for (; i < x.Length; i++)
        {
            float v = x[i] - (right ? 1 : 4);
            x[i] = Max(v, 0) + Log(1 + Exp(-Abs(v))) - .08f * x[i] - (right ? .3132617f : .035f);
        }
        return x;
    }
    internal static void Add(Tensor x, Tensor y)
    {
        int i = 0;
        for (; i <= x.Length - Vector<float>.Count; i += Vector<float>.Count)
            (new Vector<float>(x.Data, i) + new Vector<float>(y.Data, i)).CopyTo(x.Data, i);
        for (; i < x.Length; i++) x[i] += y[i];
    }
    void Norm(string p, Tensor x) => Norm(p + ".bias", p + ".log_scale", x);

    void Norm(string bias, string logScale, Tensor x)
    {
        var b = w[bias];
        float scale = Exp(w[logScale][0]);
        for (int i = 0; i < x.Length; i += b.Length)
        {
            float sum = 0;
            for (int j = 0; j < b.Length; j++) { float v = x[i + j] - b[j]; sum += v * v; }
            float f = scale / Sqrt(sum / b.Length);
            int col = 0;
            for (; col <= b.Length - Vector<float>.Count; col += Vector<float>.Count)
                (new Vector<float>(x.Data, i + col) * f).CopyTo(x.Data, i + col);
            for (; col < b.Length; col++) x[i + col] *= f;
        }
    }
    static void Blend(Tensor orig, Tensor x, float[] scale)
    {
        for (int i = 0; i < x.Length; i += scale.Length)
            for (int j = 0; j < scale.Length; j += Vector<float>.Count)
            {
                var a = new Vector<float>(orig.Data, i + j);
                (a + (new Vector<float>(x.Data, i + j) - a) * new Vector<float>(scale, j)).CopyTo(x.Data, i + j);
            }
    }

    Tensor Cache(string p, Tensor x, int length)
    {
        if (!live) return x;
        if (history.TryGetValue(p, out var old))
        {
            var combined = w.Rent(old.Length + x.Length);
            old.CopyTo(combined, 0);
            x.Span.CopyTo(combined.AsSpan(old.Length));
            w.Return(x);
            x = combined;
        }
        int keep = Math.Min(x.Length, length);
        if (old == null || old.Length != keep)
        {
            if (old != null) w.Return(old);
            history[p] = old = w.Rent(keep);
        }
        x.Span[(x.Length - keep)..].CopyTo(old);
        return x;
    }

    internal void ReleaseHistory()
    {
        w.BeginPass();
        foreach (var buffer in history.Values) w.Return(buffer);
        foreach (var buffer in projectedPositions.Values) w.Return(buffer);
        history.Clear();
        projectedPositions.Clear();
        positions.Clear();
        processed = 0;
    }

    void Conv(ConvolutionKeys keys, Tensor x, int t, int d)
    {
        var z = w.Project(keys.Input, x);
        var g = w.Temporary(x.Length);
        for (int i = 0; i < t; i++)
        {
            int c = 0;
            if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported)
                for (; c <= d - 16; c += 16)
                {
                    int index = i * 2 * d + c;
                    var gate = Vector512<float>.One / (Vector512<float>.One + AttentionExp(-Vector512.LoadUnsafe(ref z[index + d])));
                    (Vector512.LoadUnsafe(ref z[index]) * gate).StoreUnsafe(ref g[i * d + c]);
                }
            for (; c < d; c += 8)
            {
                int index = i * 2 * d + c;
                var gate = Vector256<float>.One / (Vector256<float>.One + AttentionExp(-Vector256.LoadUnsafe(ref z[index + d])));
                (Vector256.LoadUnsafe(ref z[index]) * gate).StoreUnsafe(ref g[i * d + c]);
            }
        }
        w.Return(z);
        var ca = w[keys.CausalWeight]; var cb = w[keys.CausalBias];
        var ch = w[keys.ChunkWeight]; var b = w[keys.ChunkBias];
        var scale = w[keys.ChunkScale];
        int k = ch.Length / d, r = k / 2;
        var pad = Cache(keys.Input, g, r * d);
        int prior = pad.Length / d - t;
        var y = w.Temporary(x.Length);
        if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported && d % 64 == 0)
            Filters(y, pad, ca, cb, ch, b, scale, d, k, prior);
        else
            FilterChannels(y, pad, ca, cb, ch, b, scale, d, k, prior);
        w.Return(pad);
        Residual(keys, x, Swoosh(y, true));
    }

    static void FilterChannels(Tensor y, Tensor pad, float[] ca, float[] cb, float[] ch,
        float[] bias, float[] scale, int d, int k, int prior)
    {
        int r = k / 2, t = y.Length / d, width = Vector<float>.Count;
        for (int i = 0; i < t; i++)
        {
            int causal = Math.Max(0, r - i - prior), begin = Math.Max(0, r - i), end = Math.Min(k, t + r - i);
            for (int c = 0; c < d; c += 4 * width)
            {
                var a0 = Vector.LoadUnsafe(ref cb[c]);
                var a1 = Vector.LoadUnsafe(ref cb[c + width]);
                var a2 = Vector.LoadUnsafe(ref cb[c + 2 * width]);
                var a3 = Vector.LoadUnsafe(ref cb[c + 3 * width]);
                var b0 = Vector.LoadUnsafe(ref bias[c]);
                var b1 = Vector.LoadUnsafe(ref bias[c + width]);
                var b2 = Vector.LoadUnsafe(ref bias[c + 2 * width]);
                var b3 = Vector.LoadUnsafe(ref bias[c + 3 * width]);
                int offset = (i - r + prior) * d + c;
                for (int j = causal; j <= r; j++)
                {
                    ref float input = ref pad[offset + j * d];
                    ref float filter = ref ca[c + j * d];
                    a0 += Vector.LoadUnsafe(ref input) * Vector.LoadUnsafe(ref filter);
                    a1 += Vector.LoadUnsafe(ref input, (nuint)(width)) * Vector.LoadUnsafe(ref filter, (nuint)(width));
                    a2 += Vector.LoadUnsafe(ref input, (nuint)(2 * width)) * Vector.LoadUnsafe(ref filter, (nuint)(2 * width));
                    a3 += Vector.LoadUnsafe(ref input, (nuint)(3 * width)) * Vector.LoadUnsafe(ref filter, (nuint)(3 * width));
                }
                for (int j = begin; j < end; j++)
                {
                    ref float input = ref pad[offset + j * d];
                    ref float filter = ref ch[c + j * d];
                    b0 += Vector.LoadUnsafe(ref input) * Vector.LoadUnsafe(ref filter);
                    b1 += Vector.LoadUnsafe(ref input, (nuint)(width)) * Vector.LoadUnsafe(ref filter, (nuint)(width));
                    b2 += Vector.LoadUnsafe(ref input, (nuint)(2 * width)) * Vector.LoadUnsafe(ref filter, (nuint)(2 * width));
                    b3 += Vector.LoadUnsafe(ref input, (nuint)(3 * width)) * Vector.LoadUnsafe(ref filter, (nuint)(3 * width));
                }
                int dest = i * d + c;
                (a0 + b0 * ChannelFactor(scale, d, k, i, t, c)).StoreUnsafe(ref y[dest]);
                (a1 + b1 * ChannelFactor(scale, d, k, i, t, c + width)).StoreUnsafe(ref y[dest + width]);
                (a2 + b2 * ChannelFactor(scale, d, k, i, t, c + 2 * width)).StoreUnsafe(ref y[dest + 2 * width]);
                (a3 + b3 * ChannelFactor(scale, d, k, i, t, c + 3 * width)).StoreUnsafe(ref y[dest + 3 * width]);
            }
        }
    }

    static Vector<float> ChannelFactor(float[] scale, int d, int k, int i, int t, int c)
    {
        var f = Vector<float>.One;
        if (i < k) f += Vector.LoadUnsafe(ref scale[i * d + c]);
        if (i >= t - k) f += Vector.LoadUnsafe(ref scale[(2 * k + i - t) * d + c]);
        return f;
    }

    static void Filters(Tensor y, Tensor pad, float[] ca, float[] cb, float[] ch,
        float[] bias, float[] scale, int d, int k, int prior)
    {
        int r = k / 2, t = y.Length / d;
        for (int i = 0; i < t; i++)
        {
            int causal = Math.Max(0, r - i - prior), begin = Math.Max(0, r - i), end = Math.Min(k, t + r - i);
            for (int c = 0; c < d; c += 64)
            {
                var a0 = Vector512.LoadUnsafe(ref cb[c]);
                var a1 = Vector512.LoadUnsafe(ref cb[c + 16]);
                var a2 = Vector512.LoadUnsafe(ref cb[c + 32]);
                var a3 = Vector512.LoadUnsafe(ref cb[c + 48]);
                var b0 = Vector512.LoadUnsafe(ref bias[c]);
                var b1 = Vector512.LoadUnsafe(ref bias[c + 16]);
                var b2 = Vector512.LoadUnsafe(ref bias[c + 32]);
                var b3 = Vector512.LoadUnsafe(ref bias[c + 48]);
                int offset = (i - r + prior) * d + c;
                for (int j = causal; j <= r; j++)
                {
                    ref float input = ref pad[offset + j * d];
                    ref float filter = ref ca[c + j * d];
                    a0 += Vector512.LoadUnsafe(ref input) * Vector512.LoadUnsafe(ref filter);
                    a1 += Vector512.LoadUnsafe(ref input, 16) * Vector512.LoadUnsafe(ref filter, 16);
                    a2 += Vector512.LoadUnsafe(ref input, 32) * Vector512.LoadUnsafe(ref filter, 32);
                    a3 += Vector512.LoadUnsafe(ref input, 48) * Vector512.LoadUnsafe(ref filter, 48);
                }
                for (int j = begin; j < end; j++)
                {
                    ref float input = ref pad[offset + j * d];
                    ref float filter = ref ch[c + j * d];
                    b0 += Vector512.LoadUnsafe(ref input) * Vector512.LoadUnsafe(ref filter);
                    b1 += Vector512.LoadUnsafe(ref input, 16) * Vector512.LoadUnsafe(ref filter, 16);
                    b2 += Vector512.LoadUnsafe(ref input, 32) * Vector512.LoadUnsafe(ref filter, 32);
                    b3 += Vector512.LoadUnsafe(ref input, 48) * Vector512.LoadUnsafe(ref filter, 48);
                }
                int dest = i * d + c;
                (a0 + b0 * Factor(scale, d, k, i, t, c)).StoreUnsafe(ref y[dest]);
                (a1 + b1 * Factor(scale, d, k, i, t, c + 16)).StoreUnsafe(ref y[dest + 16]);
                (a2 + b2 * Factor(scale, d, k, i, t, c + 32)).StoreUnsafe(ref y[dest + 32]);
                (a3 + b3 * Factor(scale, d, k, i, t, c + 48)).StoreUnsafe(ref y[dest + 48]);
            }
        }
    }

    static Vector512<float> Factor(float[] scale, int d, int k, int i, int t, int c)
    {
        var f = Vector512<float>.One;
        if (i < k) f += Vector512.LoadUnsafe(ref scale[i * d + c]);
        if (i >= t - k) f += Vector512.LoadUnsafe(ref scale[(2 * k + i - t) * d + c]);
        return f;
    }

    void Feed(ProjectionKeys keys, Tensor x)
    {
        if (w.HasFeedForward && w.TryFeedForward(keys, x)) return;
        Residual(keys, x, Swoosh(w.Project(keys.Input, x)));
    }

    void Residual(ProjectionKeys keys, Tensor x, Tensor y)
    {
        var projected = w.Project(keys.Output, y);
        Add(x, projected);
        w.Return(projected);
        w.Return(y);
    }

    Tensor Down(Tensor x, int d, string key)
    {
        var s = w[key].ToArray();
        Softmax(s);
        int t = x.Length / d;
        int length = (t + s.Length - 1) / s.Length * d;
        Tensor y = w.Temporary(length, clear: true);
        for (int i = 0; i < y.Length / d; i++)
            for (int j = 0; j < s.Length; j++)
                for (int c = 0; c < d; c += Vector<float>.Count)
                {
                    int offset = Math.Min(t - 1, i * s.Length + j) * d;
                    (new Vector<float>(y.Data, i * d + c) + s[j] * new Vector<float>(x.Data, offset + c)).CopyTo(y.Data, i * d + c);
                }
        return y;
    }
    int processed;
    internal Tensor Encode(ReadOnlySpan<float> features, LiveFeatures? cache = null)
    {
        Tensor x = Embed(features, cache);
        int t = x.Length / 192, dim = 192;
        var full = w.Temporary(t * 512);
        foreach (var stack in w.EncoderKeys)
        {
            int d = stack.Dimension, ds = stack.Downsample, heads = stack.Heads;
            var orig = w.Temporary(t * d, clear: d > dim);
            for (int i = 0; i < t; i++) Array.Copy(x.Data, i * dim, orig.Data, i * d, Math.Min(dim, d));
            w.Return(x);
            dim = d;
            x = ds == 1 ? orig : Down(orig, d, stack.DownsampleBias);
            int m = x.Length / d;
            left = live ? w.Left / ds : 0;
            int l = Math.Min(left, processed / ds);
            var pe = Positions(m, l);
            foreach (var layer in stack.Layers)
            {
                var start = w.Temporary(x.Length);
                x.Span.CopyTo(start.Span);
                var att = Attention(layer, x, m, heads, pe, l);
                Feed(layer.Feed1, x);
                Mix(layer.Nonlinear, x, att, m, 1, l, true);
                Mix(layer.Attention1, x, att, m, heads, l);
                Conv(layer.Conv1, x, m, d);
                Feed(layer.Feed2, x);
                Blend(start, x, w[layer.MidScale]);
                Mix(layer.Attention2, x, att, m, heads, l);
                Conv(layer.Conv2, x, m, d);
                Feed(layer.Feed3, x);
                Norm(layer.NormBias, layer.NormScale, x);
                Blend(start, x, w[layer.Scale]);
                w.Return(start);
            }
            if (ds != 1)
            {
                var up = w.Temporary(t * d);
                for (int i = 0; i < t; i++) Array.Copy(x.Data, i / ds * d, up.Data, i * d, d);
                Blend(orig, up, w[stack.OutputScale]);
                w.Return(orig);
                w.Return(x);
                x = up;
            }
            for (int i = 0; i < t; i++) Array.Copy(x.Data, i * d, full.Data, i * 512, d);
        }
        processed += t;
        w.Return(x);
        var output = Down(full, 512, "encoder.downsample_output.bias");
        w.Return(full);
        return output;
    }
}
