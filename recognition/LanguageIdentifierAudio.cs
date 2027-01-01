// Adapted from dkaraush/tinyasr src/lid/mod.rs, Apache-2.0.
namespace TinyAsr;

public sealed partial class LanguageIdentifier
{
    static readonly float[] Hann = Enumerable.Range(0, 400).Select(i => (float)(.5 - .5 * Math.Cos(Math.Tau * i / 400))).ToArray();
    static readonly (float Cos, float Sin)[] Twiddles = Enumerable.Range(0, 400).Select(i =>
    {
        var (s, c) = Math.SinCos(-Math.Tau * i / 400);
        return ((float)c, (float)s);
    }).ToArray();

    static void Fft5(Span<float> r, Span<float> im)
    {
        const float c1 = .309017f, s1 = .9510565f, c2 = -.809017f, s2 = .58778524f;
        float a = r[1] + r[4], b = r[2] + r[3], c = r[1] - r[4], e = r[2] - r[3];
        float f = im[1] + im[4], g = im[2] + im[3], h = im[1] - im[4], j = im[2] - im[3];
        float p = r[0] + c1 * a + c2 * b, q = r[0] + c2 * a + c1 * b;
        float u = im[0] + c1 * f + c2 * g, v = im[0] + c2 * f + c1 * g;
        float x = s1 * h + s2 * j, y = s2 * h - s1 * j;
        float z = s1 * c + s2 * e, w = s2 * c - s1 * e;
        r[0] = r[0] + a + b;
        im[0] = im[0] + f + g;
        r[1] = p + x; r[4] = p - x; r[2] = q + y; r[3] = q - y;
        im[1] = u - z; im[4] = u + z; im[2] = v - w; im[3] = v + w;
    }

    // TinyLID uses a 400-point periodic Hann FFT, distinct from the 512-point ASR frontend.
    static void Power(float[] pcm, int start, float[] power)
    {
        ReadOnlySpan<int> reverse = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        Span<float> gr = stackalloc float[400], gi = stackalloc float[400];
        Span<float> r = stackalloc float[16], im = stackalloc float[16];
        for (int j = 0; j < 25; j++)
        {
            im.Clear();
            for (int a = 0; a < 16; a++)
            {
                int p = 25 * a + j, i = Math.Abs(start + p);
                if (i >= pcm.Length) i = 2 * pcm.Length - 2 - i;
                r[reverse[a]] = pcm[i] * Hann[p];
            }
            for (int width = 2; width <= 16; width *= 2)
                for (int block = 0; block < 16; block += width)
                    for (int k = 0; k < width / 2; k++)
                    {
                        var (c, s) = Twiddles[k * 400 / width];
                        int a = block + k, b = a + width / 2;
                        float x = r[b] * c - im[b] * s, y = r[b] * s + im[b] * c;
                        r[b] = r[a] - x; im[b] = im[a] - y;
                        r[a] += x; im[a] += y;
                    }
            for (int k = 0; k < 16; k++)
            {
                var (c, s) = Twiddles[k * j];
                gr[25 * k + j] = r[k] * c - im[k] * s;
                gi[25 * k + j] = r[k] * s + im[k] * c;
            }
        }
        Span<float> tr = stackalloc float[25], ti = stackalloc float[25];
        for (int k = 0; k < 16; k++)
        {
            for (int j = 0; j < 5; j++)
            {
                for (int t = 0; t < 5; t++)
                {
                    r[t] = gr[25 * k + j + 5 * t];
                    im[t] = gi[25 * k + j + 5 * t];
                }
                Fft5(r, im);
                for (int t = 0; t < 5; t++)
                {
                    var (c, s) = Twiddles[16 * t * j];
                    tr[t * 5 + j] = r[t] * c - im[t] * s;
                    ti[t * 5 + j] = r[t] * s + im[t] * c;
                }
            }
            for (int j = 0; j < 5; j++)
            {
                Fft5(tr[(j * 5)..], ti[(j * 5)..]);
                for (int t = 0; t < 5; t++)
                {
                    int bin = 16 * (5 * t + j) + k;
                    if (bin >= 201) break;
                    float a = tr[j * 5 + t], b = ti[j * 5 + t];
                    power[bin] = a * a + b * b;
                }
            }
        }
    }

    static float FastLog10(float value)
    {
        int bits = BitConverter.SingleToInt32Bits(value);
        int exponent = (bits - 0x3f3504f3) >> 23;
        float m = BitConverter.Int32BitsToSingle(bits - (exponent << 23));
        float s = (m - 1) / (m + 1), z = s * s;
        float p = 2 + z * (.6666667f + z * (.4f + z * (.2857143f + z * (.2222222f + z * .1818182f))));
        return (exponent * .69314718f + s * p) * .43429448f;
    }

    float[] LogMel(float[] pcm)
    {
        int count = pcm.Length / 160;
        var mel = new float[count * mels];
        var power = new float[201];
        float max = float.NegativeInfinity;
        for (int i = 0; i < count; i++)
        {
            Power(pcm, i * 160 - 200, power);
            for (int j = 0; j < mels; j++)
            {
                float sum = 0;
                for (int b = 0; b < 201; b++)
                    sum = MathF.FusedMultiplyAdd(filters[j * 201 + b], power[b], sum);
                max = MathF.Max(max, mel[i * mels + j] = FastLog10(MathF.Max(1e-10f, sum)));
            }
        }
        for (int i = 0; i < mel.Length; i++) mel[i] = (MathF.Max(max - 8, mel[i]) + 4) / 4;
        return mel;
    }
}
