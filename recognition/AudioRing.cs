namespace TinyAsr;

// Mirror each write so any window, including a wrapped FFT frame, is contiguous.
internal sealed class AudioRing(int capacity)
{
    readonly float[] samples = new float[checked(2 * capacity)];
    int head;
    internal int Count { get; private set; }
    internal ReadOnlySpan<float> Window => samples.AsSpan(head, Count);

    internal void Append(ReadOnlySpan<float> block)
    {
        if (block.Length > capacity - Count) throw new InvalidOperationException("Audio window exceeded.");
        int tail = (head + Count) % capacity;
        int n = Math.Min(block.Length, capacity - tail);
        block[..n].CopyTo(samples.AsSpan(tail));
        block[..n].CopyTo(samples.AsSpan(tail + capacity));
        block[n..].CopyTo(samples);
        block[n..].CopyTo(samples.AsSpan(capacity));
        Count += block.Length;
    }

    internal void Advance(int count)
    {
        if ((uint)count > (uint)Count) throw new ArgumentOutOfRangeException(nameof(count));
        head = (head + count) % capacity;
        Count -= count;
    }
}
