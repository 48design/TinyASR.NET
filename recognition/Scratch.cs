namespace TinyAsr;

// One cache per model, used sequentially. Offline tensors can share size classes.
// Keep at most 48 MiB per mode and another 24 MiB for embedding tiles.
internal sealed partial class Weights
{
    sealed class Storage
    {
        internal readonly Dictionary<int, Stack<float[]>> Idle = [];
        internal int Retained;
        internal void Clear() { Idle.Clear(); Retained = 0; }
    }

    readonly Storage streaming = new(), offline = new(), embedding = new();
    Storage? current;
    float[] attention = [];
    readonly Dictionary<int, float[]> inputGates = [];

    // Layers and sessions use the model sequentially. Every attention head
    // overwrites its rectangle before the next projection reads it.
    internal float[] AttentionBuffer(int count)
    {
        if (attention.Length < count)
            attention = GC.AllocateUninitializedArray<float>((int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)count));
        return attention;
    }

    // Only the recurrent part of the LSTM depends on the utterance.
    internal float[] InputGates(int token)
    {
        if (!inputGates.TryGetValue(token, out var gates))
        {
            var row = Rent(512);
            values["decoder.embedding.weight"].AsSpan(token * 512, 512).CopyTo(row);
            inputGates[token] = gates = Linear("decoder.lstm.weight_ih_l0", row);
            Return(row);
        }
        return gates;
    }

    internal void UseEmbeddingPool(bool active) => current = active ? embedding : offline;


    internal void BeginPass(int offlineFrames = 0)
    {
        current = offlineFrames == 0 ? streaming : offline;
    }

    Dictionary<int, Stack<float[]>> idle => (current ?? offline).Idle;
    ref int retained => ref (current ?? offline).Retained;
    const int Capacity = 48 * 1024 * 1024 / sizeof(float);


    internal float[] Rent(int length, bool clear = false)
    {
        if (idle.TryGetValue(length, out var stack) && stack.TryPop(out var buffer))
        {
            retained -= length;
            if (clear) Array.Clear(buffer);
            return buffer;
        }
        return clear ? new float[length] : GC.AllocateUninitializedArray<float>(length);
    }

    internal void Return(float[] buffer)
    {
        if (buffer.Length == 0 || buffer.Length > Capacity) return;
        int limit = current == embedding ? Capacity / 2 : Capacity;
        if (buffer.Length > limit - retained)
        {
            // Exact shapes are less likely to recur than power-of-two buckets.
            for (int pass = 0; pass < 2 && buffer.Length > limit - retained; pass++)
            {
                foreach (var (size, buffers) in idle)
                {
                    if (size < 8192 || pass == 0 && System.Numerics.BitOperations.IsPow2(size)) continue;
                    retained -= size * buffers.Count;
                    buffers.Clear();
                    if (retained + buffer.Length <= limit * 3 / 4) break;
                }
            }
            if (buffer.Length > limit - retained) return;
        }
        if (!idle.TryGetValue(buffer.Length, out var stack)) idle[buffer.Length] = stack = new();
        if (stack.Count >= (current == streaming ? 48 : 6)) return;
        retained += buffer.Length;
        stack.Push(buffer);
    }
}
