// Adapted from dkaraush/tinyasr src/lid/mod.rs, Apache-2.0.
namespace TinyAsr;

public sealed partial class LanguageIdentifier
{
    public float[] PredictResampled(ReadOnlySpan<float> pcm, int sampleRate, LanguageMode mode = LanguageMode.Fast)
    {
        if (sampleRate == 16000) return Predict(pcm, mode);
        if (sampleRate is < 1000 or > 768000) throw new ArgumentOutOfRangeException(nameof(sampleRate));
        return Predict(Resample(pcm[..Math.Min(pcm.Length, 30 * sampleRate + 1024)], sampleRate, 16000), mode);
    }

    public static float[] Resample(ReadOnlySpan<float> input, int from, int to)
    {
        if (from is < 1000 or > 768000) throw new ArgumentOutOfRangeException(nameof(from));
        if (to is < 1000 or > 768000) throw new ArgumentOutOfRangeException(nameof(to));
        if (input.IsEmpty || from == to) return input.ToArray();
        int a = from, b = to;
        while (b != 0) (a, b) = (b, a % b);
        int up = to / a, down = from / a;
        int phases = Math.Min(4096, up);
        double cutoff = Math.Min(1, (double)to / from);
        int half = (int)Math.Ceiling(16 / cutoff), taps = 2 * half;
        float[] output = new float[checked((int)((long)input.Length * up / down))];
        var table = new float[phases * taps];
        var weights = new double[taps];
        for (int p = 0; p < phases; p++)
        {
            double sum = 0;
            for (int j = 0; j < taps; j++)
            {
                double dist = j - half + 1 - (double)p / phases;
                double x = dist * cutoff;
                double sinc = Math.Abs(x) < 1e-9 ? 1 : Math.Sin(Math.PI * x) / (Math.PI * x);
                sum += weights[j] = sinc * (.5 + .5 * Math.Cos(Math.PI * dist / half));
            }
            for (int j = 0; j < taps; j++) table[p * taps + j] = (float)(weights[j] / sum);
        }
        for (int i = 0; i < output.Length; i++)
        {
            long pos = (long)i * down;
            int start = (int)(pos / up) - half + 1;
            int phase = (int)(pos % up * phases / up);
            int lo = Math.Max(0, -start), hi = Math.Min(taps, input.Length - start);
            float sum = 0, norm = 0;
            for (int j = lo; j < hi; j++)
            {
                float w = table[phase * taps + j];
                sum += w * input[start + j];
                norm += w;
            }
            output[i] = lo == 0 && hi == taps ? sum : MathF.Abs(norm) > 1e-9f ? sum / norm : 0;
        }
        return output;
    }

    public static (int Start, int End)[] SpeechRanges(ReadOnlySpan<float> pcm, SpeechDetector detector)
    {
        detector.Reset();
        int start = -1, quiet = -1, end = 0, length = pcm.Length;
        List<(int Start, int End)> ranges = [];
        void Commit(int stop)
        {
            if (start < 0 || stop - start < 4000) return;
            int first = Math.Max(0, start - 3200), last = Math.Min(length, stop + 3200);
            if (ranges.Count > 0 && first <= ranges[^1].End) ranges[^1] = (ranges[^1].Start, last);
            else ranges.Add((first, last));
        }
        for (; end <= pcm.Length - 512; end += 512)
        {
            float p = detector.Probability(pcm.Slice(end, 512));
            if (start < 0)
            {
                if (p > .5f) start = end;
                continue;
            }
            if (p > .35f) { quiet = -1; continue; }
            if (quiet < 0) quiet = end;
            if (end + 512 - quiet < 1600) continue;
            Commit(quiet);
            start = quiet = -1;
        }
        Commit(quiet < 0 ? end : quiet);
        return ranges.ToArray();
    }

    public LanguagePrediction? DetectSpeech(ReadOnlySpan<float> pcm, SpeechDetector detector, params string[] candidates)
    {
        var ranges = SpeechRanges(pcm, detector);
        if (ranges.Length == 0) return null;
        var speech = new float[Math.Min(MaxSamples, ranges.Sum(r => r.End - r.Start))];
        int offset = 0;
        foreach (var (start, end) in ranges)
        {
            int length = Math.Min(end - start, speech.Length - offset);
            pcm.Slice(start, length).CopyTo(speech.AsSpan(offset));
            offset += length;
            if (offset >= speech.Length) break;
        }
        return Detect(speech, candidates);
    }
}
