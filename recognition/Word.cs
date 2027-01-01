// Adapted from dkaraush/tinyasr text.rs (words and spans), Apache-2.0.
using System.Text;

namespace TinyAsr;

public readonly record struct Word(TimeSpan Start, TimeSpan End, string Text)
{
    /// <summary>Append this unit directly to the preceding unit without a space.</summary>
    public bool Join { get; init; }
}

public sealed partial class Recognizer
{
    /// <summary>Trim silent edges from word timestamps. Resets the supplied detector before and after the utterance.</summary>
    public Word[] TranscribeWords(ReadOnlySpan<float> pcm, SpeechDetector detector)
    {
        ArgumentNullException.ThrowIfNull(detector);
        Run(pcm, 1, out Decoder? decoder);
        if (decoder == null) return [];
        bool[] voiced = new bool[(pcm.Length + 639) / 640];
        detector.Reset();
        try
        {
            // Advance Silero in 32 ms blocks up to the end of each 40 ms ASR frame.
            bool speech = false;
            int offset = 0;
            for (int i = 0; i < voiced.Length; i++)
            {
                int end = Math.Min((i + 1) * 640, pcm.Length);
                while (offset + 512 <= end)
                {
                    float probability = detector.Probability(pcm.Slice(offset, 512));
                    speech = probability > (speech ? VadOff : VadOn);
                    offset += 512;
                }
                voiced[i] = speech;
            }
        }
        finally { detector.Reset(); }
        return decoder.GetWords(pcm.Length, voiced);
    }
}

internal sealed partial class Decoder
{
    internal Word[] GetWords(long samples, bool[]? voiced = null) =>
        TimedWords(w.Pieces, emissions, samples, Writing.For(w, lang).Units, voiced);

    internal static Word[] TimedWords(string[] pieces, List<(int Token, long Frame)> tokens, long samples, string units, bool[]? voiced = null)
    {
        List<Word> words = [];
        var buffer = new StringBuilder();
        List<long>? frames = units == "word" ? null : [];
        long first = 0, last = 0, previous = 0;
        TimeSpan Time(long index) => TimeSpan.FromTicks(Math.Min(index * 640, samples) * 625);

        void AddUnit(string text, long from, long to, bool join)
        {
            // Shift by 320 ms to compensate for the transducer's emission delay.
            long start = Math.Max(previous, from - 8);
            long end = Math.Max(start + 1, to + 1 - 8);
            if (voiced != null)
            {
                while (end - start > 1 && start < voiced.Length && !voiced[start]) start++;
                while (end - start > 1 && end <= voiced.Length && !voiced[end - 1]) end--;
            }
            if (words.Count > 0 && start - previous <= 3)
                words[^1] = words[^1] with { End = Time(start) };
            words.Add(new(Time(start), Time(end), text) { Join = join });
            previous = end;
        }

        void Commit()
        {
            if (buffer.Length == 0) return;
            var text = buffer.ToString();
            if (frames != null && WritingUnits.Split(text.EnumerateRunes().ToArray(), units) is { } parts)
            {
                int offset = 0;
                foreach (var (a, b) in parts)
                {
                    int start = offset;
                    for (int i = a; i < b; i++) offset += Rune.GetRuneAt(text, offset).Utf16SequenceLength;
                    AddUnit(text[start..offset], frames[a], frames[b - 1], a > 0);
                }
            }
            else AddUnit(text, first, last, false);
            buffer.Clear();
            frames?.Clear();
        }

        foreach (var (token, at) in tokens)
        {
            if (token == 12) continue;
            var piece = pieces[token];
            if (piece.StartsWith('▁')) Commit();
            if (buffer.Length == 0) first = last = at;
            foreach (var rune in piece.EnumerateRunes())
            {
                if (rune.Value == '▁') continue;
                if (Rune.IsLetterOrDigit(rune)) last = at;
                frames?.Add(at);
                buffer.Append(rune);
            }
        }
        Commit();
        return words.ToArray();
    }
}
