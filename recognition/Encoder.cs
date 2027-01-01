// Adapted from dkaraush/tinyasr model.rs under Apache-2.0.
using System.Numerics;
using System.Runtime.Intrinsics;
using static System.MathF;

namespace TinyAsr;

internal sealed class Encoder(Weights w, int language, bool live)
{
    readonly Dictionary<string, float[]> history = [];
    int left;
    static float Sigmoid(float x) => 1 / (1 + Exp(-x));
    static float[] Swoosh(float[] x, bool right = false)
    {
        int i = 0;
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
    static void Add(float[] x, float[] y)
    {
        for (int i = 0; i < x.Length; i++) x[i] += y[i];
    }
    void Norm(string p, float[] x)
    {
        var b = w[p + ".bias"];
        float scale = Exp(w[p + ".log_scale"][0]);
        for (int i = 0; i < x.Length; i += b.Length)
        {
            float sum = 0;
            for (int j = 0; j < b.Length; j++) { float v = x[i + j] - b[j]; sum += v * v; }
            float f = scale / Sqrt(sum / b.Length);
            for (int j = 0; j < b.Length; j++) x[i + j] *= f;
        }
    }
    static void Blend(float[] orig, float[] x, float[] scale)
    {
        for (int i = 0; i < x.Length; i++) x[i] = orig[i] + (x[i] - orig[i]) * scale[i % scale.Length];
    }

    float[] Conv3(float[] x, int freq, int channels, int step, int stride, int pad, int layer)
    {
        int rows = (x.Length / (freq * channels) - 3) / step + 1, cols = (freq + 2 * pad - 3) / stride + 1;
        var col = new float[rows * cols * channels * 9];
        int dst = 0;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                for (int c = 0; c < channels; c++)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                        {
                            int f = j * stride + b - pad;
                            col[dst++] = (uint)f < freq ? x[((i * step + a) * freq + f) * channels + c] : 0;
                        }
        return Swoosh(w.Linear("encoder_embed.conv." + layer, col), true);
    }

    float[] Embed(float[] feats)
    {
        var x = Conv3(Conv3(Conv3(feats, 80, 1, 1, 1, 1, 0), 80, 8, 2, 2, 0, 4), 39, 32, 1, 2, 0, 7);
        const int row = 128 * 19;
        int t = x.Length / row - (live ? 3 : 0);
        var padded = new float[(t + 6) * row];
        x.CopyTo(padded, 3 * row);
        if (live)
        {
            if (history.TryGetValue("embed", out var prior)) prior.CopyTo(padded, 0);
            history["embed"] = padded[(t * row)..((t + 3) * row)];
        }
        const string p = "encoder_embed.convnext.";
        var dw = w[p + "depthwise_conv.weight"];
        var bias = w[p + "depthwise_conv.bias"];
        float[] y = new float[t * row];
        for (int i = 0; i < t; i++)
            for (int j = 0; j < 19; j++)
                for (int c = 0; c < 128; c += Vector<float>.Count)
                {
                    var s = new Vector<float>(bias, c);
                    for (int a = 0; a < 7; a++)
                        for (int b = Math.Max(0, 3 - j); b < Math.Min(7, 22 - j); b++)
                            s += new Vector<float>(dw, (a * 7 + b) * 128 + c) * new Vector<float>(padded, (i + a) * row + (j + b - 3) * 128 + c);
                    s.CopyTo(y, i * row + j * 128 + c);
                }
        var z = w.Linear(p + "pointwise_conv2", Swoosh(w.Linear(p + "pointwise_conv1", y)));
        Add(z, x);
        var result = w.Linear("encoder_embed.out", z);
        Norm("encoder_embed.out_norm", result);
        var lang = w["lang_embed.weight"];
        for (int i = 0; i < result.Length; i++) result[i] += lang[language * 192 + i % 192];
        return result;
    }

    float[] Cache(string p, float[] x, int length)
    {
        if (!live) return x;
        if (history.TryGetValue(p, out var old)) x = [.. old, .. x];
        history[p] = x[Math.Max(0, x.Length - length)..];
        return x;
    }
    static void Softmax(Span<float> a)
    {
        float max = float.NegativeInfinity, sum = 0;
        foreach (float v in a) max = Max(max, v);
        foreach (ref float v in a) sum += v = Exp(v - max);
        foreach (ref float v in a) v /= sum;
    }
    static float[] Positions(int t, int l)
    {
        float[] pe = new float[(l + 2 * t - 1) * 48];
        for (int i = 0; i < pe.Length / 48; i++)
        {
            float v = i - l - t + 1, c = Sqrt(48);
            float a = Atan(c * Sign(v) * (Log(Abs(v) + c) - Log(c)) / (48 / Tau));
            for (int j = 0; j < 24; j++)
                (pe[i * 48 + 2 * j + 1], pe[i * 48 + 2 * j]) = SinCos(a * (j + 1));
            pe[i * 48 + 47] = 1;
        }
        return pe;
    }

    float[] Attention(string p, float[] x, int t, int h, float[] pe, int l)
    {
        var y = w.Linear(p + ".in_proj", x);
        var pos = w.Linear(p + ".linear_pos", pe);
        int d = h * 32, width = 68 * h, tk = t + l;
        var keys = new float[t * d];
        for (int i = 0; i < t; i++) Array.Copy(y, i * width + d, keys, i * d, d);
        keys = Cache(p, keys, left * d);
        var a = new float[h * t * tk];
        for (int head = 0; head < h; head++)
            for (int i = 0; i < t; i++)
            {
                var row = a.AsSpan((head * t + i) * tk, tk);
                for (int j = 0; j < tk; j++)
                    row[j] = Weights.Dot(y, i * width + head * 32, keys, j * d + head * 32, 32)
                        + Weights.Dot(y, i * width + 2 * d + head * 4, pos, ((t - 1 - i + j) * h + head) * 4, 4);
                Softmax(row);
            }
        return a;
    }

    void Mix(string p, float[] x, float[] att, int t, int h, int l, bool nonlinear = false)
    {
        var v = w.Linear(p + ".in_proj", x);
        int d = v.Length / t / (nonlinear ? 3 : 1), size = d / h;
        var y = new float[d * t];
        float[] a = v;
        if (nonlinear)
        {
            a = new float[d * t];
            for (int i = 0; i < t; i++)
                for (int j = 0; j < d; j++) a[i * d + j] = Tanh(v[3 * i * d + j]) * v[3 * i * d + d + j];
        }
        a = Cache(p, a, left * d);
        for (int head = 0; head < h; head++)
            for (int i = 0; i < t; i++)
                for (int j = 0; j < t + l; j++)
                {
                    float f = att[(head * t + i) * (t + l) + j];
                    int b = i * d + head * size, c = j * d + head * size, k = 0;
                    for (; k <= size - Vector<float>.Count; k += Vector<float>.Count)
                        (new Vector<float>(y, b + k) + new Vector<float>(a, c + k) * f).CopyTo(y, b + k);
                    for (; k < size; k++) y[b + k] += a[c + k] * f;
                }
        if (nonlinear)
            for (int i = 0; i < t; i++)
                for (int j = 0; j < d; j++) y[i * d + j] *= v[(3 * i + 2) * d + j];
        Add(x, w.Linear(p + ".out_proj", y));
    }

    void Conv(string p, float[] x, int t, int d)
    {
        var z = w.Linear(p + ".in_proj", x);
        var g = new float[x.Length];
        for (int i = 0; i < t; i++)
            for (int c = 0; c < d; c++) g[i * d + c] = z[i * 2 * d + c] * Sigmoid(z[i * 2 * d + d + c]);
        string q = p + ".depthwise_conv.";
        var ca = w[q + "causal_conv.weight"]; var cb = w[q + "causal_conv.bias"];
        var ch = w[q + "chunkwise_conv.weight"]; var b = w[q + "chunkwise_conv.bias"];
        var scale = w[q + "chunkwise_conv_scale"];
        int k = ch.Length / d, r = k / 2;
        var pad = Cache(p, g, r * d);
        int prior = (pad.Length - g.Length) / d;
        var y = new float[g.Length];
        for (int i = 0; i < t; i++)
            for (int c = 0; c < d; c += Vector<float>.Count)
            {
                var s = new Vector<float>(cb, c);
                var v = new Vector<float>(b, c);
                var f = Vector<float>.One;
                for (int j = Math.Max(0, r - i - prior); j <= r; j++) s += new Vector<float>(ca, j * d + c) * new Vector<float>(pad, (i + j - r + prior) * d + c);
                for (int j = Math.Max(0, r - i); j < Math.Min(k, t + r - i); j++) v += new Vector<float>(ch, j * d + c) * new Vector<float>(g, (i + j - r) * d + c);
                if (i < k) f += new Vector<float>(scale, i * d + c);
                if (i >= t - k) f += new Vector<float>(scale, (2 * k + i - t) * d + c);
                (s + v * f).CopyTo(y, i * d + c);
            }
        Add(x, w.Linear(p + ".out_proj", Swoosh(y, true)));
    }

    float[] Down(float[] x, int d, string key)
    {
        var s = w[key].ToArray();
        Softmax(s);
        int t = x.Length / d;
        var y = new float[(t + s.Length - 1) / s.Length * d];
        for (int i = 0; i < y.Length / d; i++)
            for (int j = 0; j < s.Length; j++)
                for (int c = 0; c < d; c++) y[i * d + c] += s[j] * x[Math.Min(t - 1, i * s.Length + j) * d + c];
        return y;
    }
    int processed;
    internal float[] Encode(float[] features)
    {
        var x = Embed(features);
        int t = x.Length / 192, dim = 192;
        var full = new float[t * 512];
        for (int s = 0; s < 6; s++)
        {
            int d = w.Config["encoder_dim." + s], ds = w.Config["downsampling_factor." + s], heads = w.Config["num_heads." + s];
            string p = "encoder.encoders." + s + ".";
            var orig = new float[t * d];
            for (int i = 0; i < t; i++) Array.Copy(x, i * dim, orig, i * d, Math.Min(dim, d));
            dim = d;
            x = ds == 1 ? orig : Down(orig, d, p + "downsample.bias");
            int m = x.Length / d;
            left = live ? 128 / ds : 0;
            int l = Math.Min(left, processed / ds);
            var pe = Positions(m, l);
            for (int j = 0; j < w.Config["num_encoder_layers." + s]; j++)
            {
                string layer = p + (ds == 1 ? "" : "encoder.") + "layers." + j + ".";
                var start = x.ToArray();
                var att = Attention(layer + "self_attn_weights", x, m, heads, pe, l);
                void Feed(int index)
                {
                    string f = layer + "feed_forward" + index;
                    Add(x, w.Linear(f + ".out_proj", Swoosh(w.Linear(f + ".in_proj", x))));
                }
                Feed(1);
                Mix(layer + "nonlin_attention", x, att, m, 1, l, true);
                Mix(layer + "self_attn1", x, att, m, heads, l);
                Conv(layer + "conv_module1", x, m, d);
                Feed(2);
                Blend(start, x, w[layer + "bypass_mid.bypass_scale"]);
                Mix(layer + "self_attn2", x, att, m, heads, l);
                Conv(layer + "conv_module2", x, m, d);
                Feed(3);
                Norm(layer + "norm", x);
                Blend(start, x, w[layer + "bypass.bypass_scale"]);
            }
            if (ds != 1)
            {
                var up = new float[t * d];
                for (int i = 0; i < t; i++) Array.Copy(x, i / ds * d, up, i * d, d);
                Blend(orig, up, w[p + "out_combiner.bypass_scale"]);
                x = up;
            }
            for (int i = 0; i < t; i++) Array.Copy(x, i * d, full, i * 512, d);
        }
        processed += t;
        return Down(full, 512, "encoder.downsample_output.bias");
    }
}
