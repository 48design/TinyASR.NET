// Adapted from dkaraush/tinyasr zapformer.rs under Apache-2.0.
using System.Numerics;
using static System.MathF;

namespace TinyAsr;

internal sealed class ZapEncoder(Weights w, int lang)
{
    internal float[] Encode(float[] features, int chunkSize, int leftFrames)
    {
        if (features.Length < 9 * 80) return [];
        int stacks = w.Config["n_stacks"], d = w.Config["encoder_dim.0"];
        int down = w.Config.GetValueOrDefault("output_downsampling_factor", 2);
        int step = 1;
        for (int s = 0; s < stacks; s++) step = Math.Max(step, w.Config["downsampling_factor." + s]);
        if (down <= 0 || step % down != 0) throw new InvalidDataException("Invalid output downsampling factor.");
        var embedded = chunkSize > 0 ? StreamEmbed(features, d, chunkSize) : Embed(features);
        int frames = embedded.Length / d, padded = (frames + step - 1) / step * step;
        var full = w.Rent(padded * d);
        var language = w["lang_embed.weight"].AsSpan(lang * d, d);
        for (int t = 0; t < padded; t++)
        {
            int offset = Math.Min(frames - 1, t) * d;
            for (int c = 0; c < d; c++) full[t * d + c] = embedded[offset + c] * .15f + language[c];
        }
        if (chunkSize == 0) w.Return(embedded);
        int left = chunkSize > 0 ? leftFrames / chunkSize : 0;
        for (int s = 0; s < stacks; s++) Stack(full, s, padded, chunkSize, left);
        int width = d * down;
        var output = w.Rent((frames + down - 1) / down * width);
        full.AsSpan(0, output.Length).CopyTo(output);
        w.Return(full);
        Normalize(output, width, "encoder.out_norm", false);
        return output;
    }

    float[] previousFeatures = [], previousEmbedding = [];

    // A row of the convolution stack uses nine input frames at stride two.
    // ConvNeXt then sees three rows to each side. Reuse only the interior
    // whose input and full receptive field are unchanged in the new window.
    private float[] StreamEmbed(float[] features, int width, int chunk)
    {
        int growth = features.Length - previousFeatures.Length;
        int shift = growth == 0 ? chunk : 0;
        int frames = (features.Length / 80 - 7) / 2;
        int first = shift == 0 ? 0 : 3;
        int last = previousEmbedding.Length / width - shift - 3;
        int overlap = previousFeatures.Length - shift * 160;
        float[] result;
        if ((growth == 0 || growth == chunk * 160) && last > first && last >= 3 &&
            features.AsSpan(0, overlap).SequenceEqual(previousFeatures.AsSpan(shift * 160)))
        {
            result = w.Rent(frames * width);
            previousEmbedding.AsSpan((first + shift) * width, (last - first) * width)
                .CopyTo(result.AsSpan(first * width));
            if (first > 0)
            {
                var prefix = Embed(features[..(19 * 80)]);
                prefix.AsSpan(0, first * width).CopyTo(result);
                w.Return(prefix);
            }
            var suffix = Embed(features[((last - 3) * 160)..]);
            suffix.AsSpan(3 * width).CopyTo(result.AsSpan(last * width));
            w.Return(suffix);
        }
        else result = Embed(features);
        w.Return(previousEmbedding);
        previousEmbedding = result;
        if (previousFeatures.Length != features.Length) previousFeatures = new float[features.Length];
        features.CopyTo(previousFeatures, 0);
        return result;
    }

    private float[] Conv3(float[] x, int freq, int channels, int st, int sf, int pad, int layer)
    {
        int rows = (x.Length / (freq * channels) - 3) / st + 1;
        int cols = (freq + 2 * pad - 3) / sf + 1;
        var input = w.Rent(rows * cols * channels * 9);
        int offset = 0;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                for (int c = 0; c < channels; c++)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                        {
                            int f = j * sf + b - pad;
                            input[offset++] = (uint)f < freq ? x[((i * st + a) * freq + f) * channels + c] : 0;
                        }
        var result = w.Linear("encoder_embed.conv." + layer, input);
        w.Return(input);
        Swash(result);
        return result;
    }

    private static void Swash(Span<float> x)
    {
        foreach (ref float v in x)
        {
            float t = 4 * v - 1;
            v = .25f * (Max(t, 0) + Log(1 + Exp(-Abs(t)))) - .08f * v - .07831542f;
        }
    }

    private float[] Embed(float[] features)
    {
        var a = Conv3(features, 80, 1, 1, 1, 1, 0);
        var b = Conv3(a, 80, 16, 2, 2, 0, 3);
        w.Return(a);
        var x = Conv3(b, 39, 64, 1, 2, 0, 5);
        w.Return(b);
        const int row = 19 * 128;
        int t = x.Length / row;
        const string prefix = "encoder_embed.convnext.";
        var dw = w[prefix + "depthwise_conv.weight"];
        var bias = w[prefix + "depthwise_conv.bias"];
        var y = w.Rent(x.Length);
        var taps = w.Rent(dw.Length);
        for (int c = 0; c < 128; c++)
            for (int k = 0; k < 49; k++) taps[k * 128 + c] = dw[c * 49 + k];
        for (int i = 0; i < t; i++)
            for (int f = 0; f < 19; f++)
                for (int c = 0; c < 128; c += Vector<float>.Count)
                {
                    var acc = new Vector<float>(bias, c);
                    for (int j = Math.Max(0, 3 - i); j < Math.Min(7, t + 3 - i); j++)
                        for (int k = Math.Max(0, 3 - f); k < Math.Min(7, 22 - f); k++)
                            acc += new Vector<float>(taps, (j * 7 + k) * 128 + c)
                                * new Vector<float>(x, (i + j - 3) * row + (f + k - 3) * 128 + c);
                    acc.CopyTo(y, i * row + f * 128 + c);
                }
        w.Return(taps);
        var hidden = w.Linear(prefix + "pointwise_conv1", y);
        Swash(hidden);
        var z = w.Linear(prefix + "pointwise_conv2", hidden);
        w.Return(hidden);
        for (int i = 0; i < t; i++)
            for (int f = 0; f < 19; f++)
                for (int c = 0; c < 128; c++)
                {
                    int src = i * row + f * 128 + c;
                    y[i * row + c * 19 + f] = z[src] + x[src];
                }
        w.Return(z);
        w.Return(x);
        var output = w.Linear("encoder_embed.out", y);
        w.Return(y);
        return output;
    }

    private void Normalize(float[] x, int d, string key, bool causal)
    {
        float scale = w[key + ".scale"][0];
        float offset = causal ? w[key + ".offset"][0] : 0;
        float ballast = causal ? 100 * Abs(w[key + ".ballast_frames"][0]) : 0;
        float rms = causal ? w[key + ".ballast_rms"][0] : 0;
        float run = ballast * rms * rms;
        float eps = causal ? 0 : w[key + ".eps"][0];
        float eps2 = Max(eps * eps, 1e-12f);
        for (int i = 0; i < x.Length; i += d)
        {
            float ms = Weights.Dot(x, i, x, i, d) * (1f / d);
            run += ms;
            float mult = causal ? scale * Sqrt((ballast + (i / d + 1)) / Max(1e-12f, run)) + offset : scale / Sqrt(ms + eps2);
            for (int j = 0; j < d; j++)
            {
                float v = x[i + j] * mult;
                x[i + j] = causal ? Math.Clamp(v, -5f, 5f) : v;
            }
        }
    }

    private float[] Basis(int t)
    {
        Span<double> frequencies = stackalloc double[64];
        frequencies[0] = 0;
        double low = Math.Log(.001), high = Math.Log(1.001);
        for (int k = 1; k < 64; k++)
            frequencies[k] = Math.PI * (Math.Exp(low + (high - low) * k / 63) - .001);

        var basis = w.Rent((2 * t - 1) * 128);
        int center = (t - 1) * 128;
        basis.AsSpan(center, 64).Fill(1);
        basis.AsSpan(center + 64, 64).Clear();
        for (int k = 0; k < 64; k++)
        {
            double c = frequencies[k];
            double wl = k == 0 ? frequencies[1] : c - frequencies[k - 1];
            double wr = k == 63 ? wl : frequencies[k + 1] - c;
            double scale = 2 / (wl + wr);
            for (int lag = 1; lag < t; lag++)
            {
                var (sin, cos) = Math.SinCos(c * lag);
                var (sr, cr) = Math.SinCos((c - wr) * lag);
                var (sl, cl) = Math.SinCos((c + wl) * lag);
                double l = wl * (lag * lag), r = wr * (lag * lag);
                float re = (float)(((cos - cr) / r + (cos - cl) / l) * scale);
                float im = (float)(((sin - sr) / r + (sin - sl) / l) * scale);
                int pos = center + lag * 128 + k, neg = center - lag * 128 + k;
                basis[pos] = basis[neg] = re;
                basis[pos + 64] = im;
                basis[neg + 64] = -im;
            }
        }
        return basis;
    }

    private void Stack(float[] full, int s, int padded, int chunkSize, int left)
    {
        int C(string name) => w.Config[name + "." + s];
        int ds = C("downsampling_factor"), d = C("encoder_dim"), layers = C("num_encoder_layers");
        if (ds <= 0 || padded % ds != 0) throw new InvalidDataException("Invalid Zapformer downsampling factor.");
        int t = padded / ds, kernel = C("cnn_module_kernel");
        string p = "encoder.encoders." + s;
        var x = w.Linear(p + ".proj", full);
        var residual = w[p + ".residual_scales"];
        float inputScale = w[p + ".input_scale"][0];
        var bypass = w.Rent(x.Length);
        for (int i = 0; i < x.Length; i++)
        {
            bypass[i] = residual[0] * x[i];
            x[i] *= inputScale;
        }

        var basis = Basis(t);
        var original = w.Rent(x.Length);
        for (int l = 0; l < layers; l++)
        {
            string key = p + ".layers." + l;
            x.CopyTo(original, 0);
            Feed(x, key + ".feed_forward1");
            Attention(x, original, key + ".self_attn", t, d, basis, chunkSize / ds, left,
                C("num_heads"), C("query_head_dim"), C("pos_head_dim"), C("value_head_dim"));
            if (kernel > 0)
            {
                Convolution(x, key + ".conv_module", t, d, kernel);
                Feed(x, key + ".feed_forward2");
            }
            for (int i = 0; i < x.Length; i++) x[i] = original[i] + .25f * (x[i] - original[i]);
            Normalize(x, d, key + ".norm", true);
            for (int i = 0; i < x.Length; i++) bypass[i] += x[i] * residual[l + 1];
        }
        w.Return(original);
        w.Return(basis);
        w.Return(x);

        // The inverse projection shares the weights of the forward projection.
        var projection = w[p + ".proj.weight"];
        int width = full.Length / t;
        for (int i = 0; i < t; i++)
            for (int c = 0; c < d; c++)
                Accumulate(full, i * width, projection, c * width, bypass[i * d + c], width);
        w.Return(bypass);
    }

    private static void Accumulate(float[] dest, int offset, float[] src, int start, float weight, int n)
    {
        int j = 0;
        for (; j <= n - Vector<float>.Count; j += Vector<float>.Count)
            (new Vector<float>(dest, offset + j) + new Vector<float>(src, start + j) * weight).CopyTo(dest, offset + j);
        for (; j < n; j++) dest[offset + j] += src[start + j] * weight;
    }

    private static float Sigmoid(float x) => 1 / (1 + Exp(-x));

    private void Project(float[] x, string key, float[] y, bool silu)
    {
        if (silu)
            for (int i = 0; i < y.Length; i++) y[i] *= Sigmoid(y[i]);
        var delta = w.Linear(key + ".out_proj", y);
        w.Return(y);
        for (int i = 0; i < x.Length; i++) x[i] += delta[i];
        w.Return(delta);
    }

    private void Feed(float[] x, string key) => Project(x, key, w.Linear(key + ".in_proj", x), true);

    private void Convolution(float[] x, string key, int t, int d, int kernel)
    {
        var y = w.Rent(x.Length);
        for (int i = 0; i < x.Length; i++) y[i] = x[i] * 3;
        var pairs = w.Linear(key + ".in_proj", y);
        var dw = w[key + ".depthwise_conv.weight"];
        var weights = w[key + ".weighted_mean.weights"];
        var running = w.Rent(d, clear: true);
        for (int i = 0; i < t; i++)
        {
            int start = Math.Max(0, kernel - i - 1);
            float inv = 1f / (i + 1);
            for (int j = 0; j < d; j++)
            {
                float sum = 0;
                for (int tap = start; tap < kernel; tap++)
                    sum += dw[j * kernel + tap] * pairs[(i + tap - kernel + 1) * 2 * d + j];
                running[j] += pairs[2 * i * d + j];
                y[i * d + j] = (sum + running[j] * inv * weights[j]) * Sigmoid(pairs[(2 * i + 1) * d + j]);
            }
        }
        w.Return(pairs);
        w.Return(running);
        Project(x, key, y, true);
    }

    private void Attention(float[] x, float[] original, string key, int t, int d, float[] basis,
        int chunk, int left, int heads, int qd, int pd, int vd)
    {
        int q = qd * heads, v = vd * heads, pos = pd * heads, stride = q * 2 + pos;
        var normalized = w.Rent(original.Length);
        original.CopyTo(normalized, 0);
        Normalize(normalized, d, key + ".in_norm", false);
        var qkp = w.Linear(key + ".qkp_in_proj", normalized);
        w.Return(normalized);
        float scale = 1 / Sqrt(qd);
        for (int i = 0; i < t; i++)
            for (int j = 0; j < q; j++) qkp[i * stride + j] *= scale;

        var rel = w[key + ".rel_pos.weight"];
        var lags = w.Rent((2 * t - 1) * pos);
        for (int lag = 0; lag < 2 * t - 1; lag++)
            for (int j = 0; j < pos; j++)
                lags[lag * pos + j] = Weights.Dot(basis, lag * 128, rel, j * 128, 128);

        var vg = w.Linear(key + ".vg_in_proj", x);
        var values = w.Rent(t * v);
        for (int i = 0; i < t; i++)
            for (int c = 0; c < v; c++)
                values[i * v + c] = vg[i * 3 * v + c] * Sigmoid(vg[(i * 3 + 1) * v + c]);

        var output = w.Rent(t * v, clear: true);
        var row = w.Rent(t);
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < t; i++)
            {
                int lo = chunk == 0 ? 0 : Math.Max(0, i / chunk - left) * chunk;
                int end = chunk == 0 ? t : Math.Min(t, (i / chunk + 1) * chunk);
                float max = float.NegativeInfinity;
                for (int j = lo; j < end; j++)
                {
                    float score = Weights.Dot(qkp, i * stride + h * qd, qkp, j * stride + q + h * qd, qd);
                    int a = i * stride + 2 * q + h * pd, b = (t - 1 - i + j) * pos + h * pd;
                    float bias = 0;
                    for (int k = 0; k < pd; k++) bias += qkp[a + k] * lags[b + k];
                    max = Max(max, row[j] = score + bias);
                }
                float total = 0;
                for (int j = lo; j < end; j++) total += row[j] = Exp(row[j] - max);
                float inv = 1 / total;
                for (int j = lo; j < end; j++)
                    Accumulate(output, i * v + h * vd, values, j * v + h * vd, row[j] * inv, vd);
            }
        w.Return(lags);
        w.Return(row);
        w.Return(qkp);

        var weights = w[key + ".weighted_mean.weights"];
        var running = w.Rent(v, clear: true);
        for (int i = 0; i < t; i++)
        {
            float inv = 1f / (i + 1);
            for (int c = 0; c < v; c++)
            {
                running[c] += values[i * v + c];
                int index = i * v + c;
                output[index] = (output[index] + running[c] * inv * weights[c]) * Sigmoid(vg[(i * 3 + 2) * v + c]);
            }
        }
        w.Return(running);
        w.Return(values);
        w.Return(vg);
        Project(x, key, output, false);
    }
}
