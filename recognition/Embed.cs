// Adapted from dkaraush/tinyasr model.rs under Apache-2.0.
using System.Numerics;
using System.Runtime.Intrinsics;

namespace TinyAsr;

internal sealed partial class Encoder
{
    // One mel bin produces eight channels. Transpose the nine filters once per block.
    float[] MelConv(ReadOnlySpan<float> x)
    {
        const int bins = 80;
        var weights = w["encoder_embed.conv.0.weight"];
        var bias = Vector256.Create<float>(w["encoder_embed.conv.0.bias"]);
        Span<Vector256<float>> filters = stackalloc Vector256<float>[9];
        for (int tap = 0; tap < 9; tap++)
            filters[tap] = Vector256.Create(weights[tap], weights[9 + tap], weights[18 + tap], weights[27 + tap],
                weights[36 + tap], weights[45 + tap], weights[54 + tap], weights[63 + tap]);
        var y = w.Rent((x.Length - 2 * bins) * 8);
        for (int i = 0; i < x.Length - 2 * bins; i += bins)
            for (int j = 0; j < bins; j++)
            {
                int p = i + j;
                var a = filters[0] * (j == 0 ? 0f : x[p - 1]) + filters[1] * x[p];
                var b = filters[2] * (j == bins - 1 ? 0f : x[p + 1]) + filters[3] * (j == 0 ? 0f : x[p + bins - 1]);
                var c = filters[4] * x[p + bins] + filters[5] * (j == bins - 1 ? 0f : x[p + bins + 1]);
                var d = filters[6] * (j == 0 ? 0f : x[p + 2 * bins - 1]) + filters[7] * x[p + 2 * bins];
                var e = filters[8] * (j == bins - 1 ? 0f : x[p + 2 * bins + 1]);
                (((a + b) + (c + d)) + e + bias).StoreUnsafe(ref y[p * 8]);
            }
        return Swoosh(y, true).Data;
    }

    float[] Conv3(float[] x, int freq, int channels, int step, string name)
    {
        int row = freq * channels, rows = (x.Length / row - 3) / step + 1, cols = (freq - 3) / 2 + 1;
        var col = w.Rent(rows * cols * channels * 9);
        int dst = 0;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                for (int a = 0; a < 3; a++)
                {
                    x.AsSpan((i * step + a) * row + j * 2 * channels, 3 * channels).CopyTo(col.AsSpan(dst));
                    dst += 3 * channels;
                }
        w.Return(x);
        var y = w.Linear(name, col);
        w.Return(col);
        return Swoosh(y, true).Data;
    }

    static void Depthwise(float[] padded, float[] y, float[] dw, float[] bias)
    {
        const int row = 19 * 128;
        if (dw.Length != 49 * 128 || bias.Length != 128) throw new InvalidDataException("Invalid depthwise convolution");
        for (int i = 0; i < y.Length / row; i++)
            for (int j = 0; j < 19; j++)
            {
                if (Vector512.IsHardwareAccelerated)
                {
                    var s0 = Vector512.LoadUnsafe(ref bias[0]);
                    var s1 = Vector512.LoadUnsafe(ref bias[16]);
                    var s2 = Vector512.LoadUnsafe(ref bias[32]);
                    var s3 = Vector512.LoadUnsafe(ref bias[48]);
                    var s4 = Vector512.LoadUnsafe(ref bias[64]);
                    var s5 = Vector512.LoadUnsafe(ref bias[80]);
                    var s6 = Vector512.LoadUnsafe(ref bias[96]);
                    var s7 = Vector512.LoadUnsafe(ref bias[112]);
                    for (int a = 0; a < 7; a++)
                        for (int b = Math.Max(0, 3 - j); b < Math.Min(7, 22 - j); b++)
                        {
                            ref float filter = ref dw[(a * 7 + b) * 128];
                            ref float input = ref padded[(i + a) * row + (j + b - 3) * 128];
                            s0 += Vector512.LoadUnsafe(ref filter) * Vector512.LoadUnsafe(ref input);
                            s1 += Vector512.LoadUnsafe(ref filter, 16) * Vector512.LoadUnsafe(ref input, 16);
                            s2 += Vector512.LoadUnsafe(ref filter, 32) * Vector512.LoadUnsafe(ref input, 32);
                            s3 += Vector512.LoadUnsafe(ref filter, 48) * Vector512.LoadUnsafe(ref input, 48);
                            s4 += Vector512.LoadUnsafe(ref filter, 64) * Vector512.LoadUnsafe(ref input, 64);
                            s5 += Vector512.LoadUnsafe(ref filter, 80) * Vector512.LoadUnsafe(ref input, 80);
                            s6 += Vector512.LoadUnsafe(ref filter, 96) * Vector512.LoadUnsafe(ref input, 96);
                            s7 += Vector512.LoadUnsafe(ref filter, 112) * Vector512.LoadUnsafe(ref input, 112);
                        }
                    ref float output = ref y[i * row + j * 128];
                    s0.StoreUnsafe(ref output);
                    s1.StoreUnsafe(ref output, 16);
                    s2.StoreUnsafe(ref output, 32);
                    s3.StoreUnsafe(ref output, 48);
                    s4.StoreUnsafe(ref output, 64);
                    s5.StoreUnsafe(ref output, 80);
                    s6.StoreUnsafe(ref output, 96);
                    s7.StoreUnsafe(ref output, 112);
                    continue;
                }
                int width = Vector<float>.Count;
                for (int c = 0; c < 128; c += 4 * width)
                {
                    var s0 = new Vector<float>(bias, c);
                    var s1 = new Vector<float>(bias, c + width);
                    var s2 = new Vector<float>(bias, c + 2 * width);
                    var s3 = new Vector<float>(bias, c + 3 * width);
                    for (int a = 0; a < 7; a++)
                        for (int b = Math.Max(0, 3 - j); b < Math.Min(7, 22 - j); b++)
                        {
                            ref float filter = ref dw[(a * 7 + b) * 128 + c];
                            ref float input = ref padded[(i + a) * row + (j + b - 3) * 128 + c];
                            s0 += Vector.LoadUnsafe(ref filter) * Vector.LoadUnsafe(ref input);
                            s1 += Vector.LoadUnsafe(ref filter, (nuint)width) * Vector.LoadUnsafe(ref input, (nuint)width);
                            s2 += Vector.LoadUnsafe(ref filter, (nuint)(2 * width)) * Vector.LoadUnsafe(ref input, (nuint)(2 * width));
                            s3 += Vector.LoadUnsafe(ref filter, (nuint)(3 * width)) * Vector.LoadUnsafe(ref input, (nuint)(3 * width));
                        }
                    int offset = i * row + j * 128 + c;
                    s0.CopyTo(y, offset);
                    s1.CopyTo(y, offset + width);
                    s2.CopyTo(y, offset + 2 * width);
                    s3.CopyTo(y, offset + 3 * width);
                }
            }
    }

    Tensor Embed(ReadOnlySpan<float> feats, LiveFeatures? cache)
    {
        const int block = 48;
        int count = (feats.Length / 80 - 7) / 2;
        if (live || count <= block) return EmbedBlock(feats);
        var all = w.Temporary(count * 192);
        int reused = cache?.RestoreRows(all.Span, block) ?? 0;
        w.UseEmbeddingPool(true);
        for (int first = reused; first < count; first += block)
        {
            int length = Math.Min(block, count - first);
            int begin = Math.Max(first - 3, 0), end = Math.Min(first + length + 3, count);
            // Keep the first and final tiles the same size as interior tiles
            // when only a few extra rows are needed for alignment.
            if (count >= block + 6)
            {
                if (begin == 0) end = block + 6;
                else if (end == count) begin = count - block - 6;
            }
            // ConvNeXt needs three neighboring frames on either side. Each output
            // of the strided front end covers nine mel frames and advances by two.
            var result = EmbedBlock(feats.Slice(160 * begin, (2 * (end - begin) + 7) * 80));
            result.AsSpan((first - begin) * 192, length * 192).CopyTo(all.Span[(first * 192)..]);
            w.Return(result);
        }
        w.UseEmbeddingPool(false);
        cache?.SaveRows(all.Span, reused);
        return all;
    }

    float[] EmbedBlock(ReadOnlySpan<float> feats)
    {
        var x = Conv3(Conv3(MelConv(feats), 80, 8, 2, "encoder_embed.conv.4"), 39, 32, 1, "encoder_embed.conv.7");
        const int row = 128 * 19;
        int t = x.Length / row - (live ? 3 : 0);
        var padded = w.Rent((t + 6) * row);
        padded.AsSpan(0, 3 * row).Clear();
        x.CopyTo(padded, 3 * row);
        if (live)
        {
            if (history.TryGetValue("embed", out var prior)) prior.CopyTo(padded, 0);
            else history["embed"] = prior = new float[3 * row];
            padded.AsSpan(t * row, 3 * row).CopyTo(prior);
        }
        else padded.AsSpan((t + 3) * row).Clear();
        const string p = "encoder_embed.convnext.";
        var dw = w[p + "depthwise_conv.weight"];
        var bias = w[p + "depthwise_conv.bias"];
        float[] y = w.Rent(t * row);
        Depthwise(padded, y, dw, bias);
        w.Return(padded);
        var u = Swoosh(w.Linear(p + "pointwise_conv1", y)).Data;
        w.Return(y);
        var z = w.Linear(p + "pointwise_conv2", u);
        w.Return(u);
        Add(z, x);
        w.Return(x);
        var result = w.Linear("encoder_embed.out", z);
        w.Return(z);
        Norm("encoder_embed.out_norm", result);
        var lang = w["lang_embed.weight"];
        for (int i = 0; i < result.Length; i++) result[i] += lang[language * 192 + i % 192];
        return result;
    }
}
