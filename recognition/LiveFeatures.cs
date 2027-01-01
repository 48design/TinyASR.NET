using TinyAsr.Audio;

namespace TinyAsr;

// Absolute frame IDs include the compressed pauses. A changed pause or left
// context invalidates all later frames. Tail padding never enters the prefix.
internal sealed class LiveFeatures
{
    const int Frame = 640, Limit = 750;
    readonly float[] samples = new float[Frame * Limit];
    readonly float[] mel = new float[Limit * 4 * LogMel.Bins];
    readonly long[] previous = new long[Limit];
    readonly float[] embedding = new float[Limit * 2 * 192];
    int priorCount, prefix, savedRows;
    internal int ReusedMelFrames { get; private set; }
    internal int ReusedEmbeddingRows { get; private set; }

    internal ReadOnlySpan<float> Assemble(ReadOnlySpan<float> audio, long origin, List<long> map)
    {
        if (map.Count > Limit - 20) throw new InvalidOperationException("Live context exceeds 30 seconds.");
        int same = 0;
        while (same < Math.Min(map.Count, priorCount) && previous[same] == map[same]) same++;
        for (int i = same; i < map.Count; i++)
        {
            previous[i] = map[i];
            audio.Slice(checked((int)(map[i] - origin)) * Frame, Frame).CopyTo(samples.AsSpan(i * Frame));
        }
        samples.AsSpan(map.Count * Frame, 20 * Frame).Clear();
        // Keep only windows fully covered by unchanged samples (including the FFT halo).
        prefix = LogMel.FrameCount(same * Frame, false);
        priorCount = map.Count;
        return samples.AsSpan(0, (map.Count + 20) * Frame);
    }

    internal ReadOnlySpan<float> Features(LogMel extractor, ReadOnlySpan<float> pcm, int count)
    {
        ReusedMelFrames += prefix;
        for (int i = prefix; i < count; i++) extractor.Frame(pcm, i, mel.AsSpan(i * LogMel.Bins));
        return mel.AsSpan(0, count * LogMel.Bins);
    }

    internal int RestoreRows(Span<float> target, int block)
    {
        // Nine input frames per stride-two row, plus three ConvNeXt rows to the right.
        int rows = Math.Min(savedRows, Math.Max(0, (prefix - 7) / 2 - 3)) / block * block;
        embedding.AsSpan(0, rows * 192).CopyTo(target);
        ReusedEmbeddingRows += rows;
        return rows;
    }

    internal void SaveRows(ReadOnlySpan<float> source, int first)
    {
        source[(first * 192)..].CopyTo(embedding.AsSpan(first * 192));
        savedRows = source.Length / 192;
    }
}
