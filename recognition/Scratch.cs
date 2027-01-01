namespace TinyAsr;

// One cache per model, used sequentially. Exact lengths matter because tensor shapes
// are inferred from array lengths. Retain at most 48 MiB per mode across utterances.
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
            attention = GC.AllocateUninitializedArray<float>(count);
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

    int previousFrames;

    internal void BeginPass(int offlineFrames = 0)
    {
        current = offlineFrames == 0 ? streaming : offline;
        if (offlineFrames > 0 && previousFrames != offlineFrames)
        {
            offline.Clear();
            previousFrames = offlineFrames;
        }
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
            // Evict old tensor shapes once the current layer needs the space.
            foreach (var (size, buffers) in idle)
            {
                if (size < 8192) continue;
                retained -= size * buffers.Count;
                buffers.Clear();
                if (retained + buffer.Length <= limit * 3 / 4) break;
            }
            if (buffer.Length > limit - retained) return;
        }
        if (!idle.TryGetValue(buffer.Length, out var stack)) idle[buffer.Length] = stack = new();
        if (stack.Count >= 6) return;
        retained += buffer.Length;
        stack.Push(buffer);
    }
}
