// Adapted from TinyASR src/fbank.rs under Apache-2.0. See NOTICE.md.
namespace TinyAsr.Audio;

public sealed class LogMel
{
    public const int Bins = 80;
    private readonly float[] window = new float[400];
    private readonly (float C, float S)[] tw = new (float, float)[256];
    private readonly (int First, float[] Weights)[] filters = new (int, float[])[Bins];

    public LogMel()
    {
        for (int i = 0; i < window.Length; i++)
            window[i] = (float)Math.Pow(.5 - .5 * Math.Cos(Math.Tau * i / 399), .85);
        for (int i = 0; i < tw.Length; i++)
        {
            double angle = -Math.Tau * i / 512;
            tw[i] = ((float)Math.Cos(angle), (float)Math.Sin(angle));
        }
        static double Mel(double f) => 1127 * Math.Log(1 + f / 700);
        double lo = Mel(20), delta = (Mel(7600) - lo) / (Bins + 1);
        for (int b = 0; b < Bins; b++)
        {
            double l = lo + b * delta, c = lo + (b + 1) * delta, r = lo + (b + 2) * delta;
            List<float> weights = [];
            int first = 0;
            for (int i = 0; i < 256; i++)
            {
                double m = Mel(i * 16000d / 512);
                if (m <= l || m >= r) continue;
                if (weights.Count == 0) first = i;
                weights.Add((float)(m <= c ? (m - l) / (c - l) : (r - m) / (r - c)));
            }
            filters[b] = (first, weights.ToArray());
        }
    }

    public static int FrameCount(int samples, bool complete = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(samples);
        return complete ? (int)((samples + 80L) / 160) : Math.Max(0, (samples - 120) / 160);
    }

    public void Frame(ReadOnlySpan<float> pcm, int index, Span<float> output)
    {
        if ((uint)index >= FrameCount(pcm.Length)) throw new ArgumentOutOfRangeException(nameof(index));
        if (output.Length < Bins) throw new ArgumentException("Expected 80 bins.", nameof(output));
        Span<float> w = stackalloc float[400];
        float mean = 0;
        for (int i = 0; i < w.Length; i++)
        {
            long j = 160L * index - 120 + i;
            while (j < 0 || j >= pcm.Length) j = j < 0 ? -j - 1 : 2L * pcm.Length - j - 1;
            mean += w[i] = pcm[(int)j];
        }
        mean /= 400;
        for (int i = 0; i < 400; i++) w[i] -= mean;
        for (int i = 399; i >= 0; i--) w[i] -= .97f * w[Math.Max(0, i - 1)];

        Span<float> re = stackalloc float[256], im = stackalloc float[256], power = stackalloc float[256];
        re.Clear();
        im.Clear();
        for (int i = 0; i < 200; i++)
        {
            re[i] = w[2*i] * window[2*i];
            im[i] = w[2*i+1] * window[2*i+1];
        }
        Transform(re, im);
        power[0] = (re[0] + im[0]) * (re[0] + im[0]);
        for (int i = 1; i < 128; i++)
        {
            int j = 256 - i;
            float er = .5f * (re[i] + re[j]), ei = .5f * (im[i] - im[j]);
            float or = .5f * (im[i] + im[j]), oi = .5f * (re[j] - re[i]);
            var (c, s) = tw[i];
            float tr = or*c - oi*s, ti = or*s + oi*c;
            power[i] = (er+tr)*(er+tr) + (ei+ti)*(ei+ti);
            power[j] = (er-tr)*(er-tr) + (ti-ei)*(ti-ei);
        }
        power[128] = re[128]*re[128] + im[128]*im[128];
        for (int b = 0; b < Bins; b++)
        {
            var (first, weights) = filters[b];
            float sum = 0;
            for (int j = 0; j < weights.Length; j++) sum += weights[j] * power[first+j];
            output[b] = MathF.Log(MathF.Max(sum, 1f / 8388608));
        }
    }

    private void Transform(Span<float> re, Span<float> im)
    {
        for (int i = 1, j = 0; i < 256; i++)
        {
            int bit = 128;
            while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
            j |= bit;
            if (i >= j) continue;
            (re[i], re[j]) = (re[j], re[i]);
            (im[i], im[j]) = (im[j], im[i]);
        }
        for (int len = 2; len <= 256; len *= 2)
        for (int start = 0; start < 256; start += len)
        for (int k = 0; k < len / 2; k++)
        {
            int a = start + k, b = a + len / 2;
            var (c, s) = tw[k * (512 / len)];
            float x = re[b]*c - im[b]*s, y = re[b]*s + im[b]*c;
            re[b] = re[a] - x;
            im[b] = im[a] - y;
            re[a] += x;
            im[a] += y;
        }
    }
}
