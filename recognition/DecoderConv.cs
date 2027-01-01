// Adapted from dkaraush/tinyasr model.rs decoder_conv2_pre and decoder_y.
namespace TinyAsr;

internal sealed partial class Decoder
{
    float[] Convolution()
    {
        int count = w.Config["context"], length = Math.Max(1, w.Config.GetValueOrDefault("dec_conv2_k"));
        int first = count + 1 - length;
        var emb = w["decoder.embedding.weight"];
        var kernel = w["decoder.conv.weight"];
        var y = w.Rent(512);
        var dw = length > 1 ? w["decoder.conv2_dw.weight"] : null;
        var filtered = length > 1 ? w["decoder.conv2_dw.bias"].ToArray() : null;
        for (int t = 0; t < length; t++)
            for (int channel = 0; channel < 512; channel++)
            {
                float sum = 0;
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < first; k++)
                    {
                        int token = context[16 - count + t + k];
                        sum += kernel[(channel * 4 + j) * first + k] * emb[token * 512 + (channel & ~3) + j];
                    }
                y[channel] = Math.Max(0, sum);
                if (filtered != null) filtered[channel] += dw![channel * length + t] * y[channel];
            }
        if (filtered == null) return y;
        var input = w.Linear("decoder.conv2_in", filtered);
        var mid = w.Rent(256);
        for (int j = 0; j < mid.Length; j++)
        {
            float gate = input[256 + j];
            mid[j] = input[j] * (gate * Sig(gate));
        }
        var residual = w.Linear("decoder.conv2_out", mid);
        float scale = w["decoder.conv2_gate.g"][0];
        for (int j = 0; j < 512; j++) y[j] += scale * residual[j];
        w.Return(input);
        w.Return(mid);
        w.Return(residual);
        return y;
    }
}
