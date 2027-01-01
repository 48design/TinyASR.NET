namespace TinyAsr;

public sealed partial class Recognizer
{
    /// <summary>Transcribe prerecorded audio in bounded full-context segments, without running a live pass.</summary>
    public IEnumerable<Segment> TranscribeRecording(ReadOnlyMemory<float> samples, SpeechDetector detector,
        int beamWidth = 1, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(detector);
        ArgumentOutOfRangeException.ThrowIfLessThan(beamWidth, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(beamWidth, 16);
        detector.Reset();
        try
        {
            int start = 0, quiet = 0;
            bool speaking = false;
            var frame = new float[512];
            for (int position = 0; position < samples.Length;)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = Math.Min(512, samples.Length - position);
                samples.Slice(position, count).CopyTo(frame);
                if (count < frame.Length) Array.Clear(frame, count, frame.Length - count);
                position += count;
                float probability = detector.Probability(frame);
                if (!speaking)
                {
                    if (probability <= VadOn) continue;
                    speaking = true;
                    quiet = 0;
                    start = Math.Max(start, position - count - 5120);
                }
                quiet = probability <= VadOff ? quiet + 1 : 0;
                bool cut = position == samples.Length || position - start >= 320000 || quiet >= 94;
                string? transcript = null;
                if (!cut && HasTurnHead && quiet == 16)
                {
                    var (text, probabilityDone) = TranscribeTurn(samples.Span[start..(position - 8 * 512)]);
                    cut = probabilityDone > .5f;
                    if (cut && beamWidth == 1) transcript = text;
                }
                if (!cut) continue;
                int end = position - Math.Max(0, quiet - 25) * 512;
                transcript ??= Transcribe(samples.Span[start..end], beamWidth);
                if (transcript.Length > 0)
                    yield return new Segment(TimeSpan.FromTicks(start * 625L), TimeSpan.FromTicks(end * 625L), transcript);
                speaking = false;
                start = position;
            }
        }
        finally { detector.Reset(); }
    }

    public TimeSpan ChunkDuration => TimeSpan.FromMilliseconds(weights.Chunk * 20);
}
