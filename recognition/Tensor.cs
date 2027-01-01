using System.Numerics;

namespace TinyAsr;

// Keep the logical shape separate from the storage capacity. Offline utterances
// rarely have identical lengths, but most layers can reuse a few buffer sizes.
internal readonly struct Tensor
{
    internal readonly float[] Data;
    internal readonly int Length;
    internal Tensor(float[] data, int length)
    {
        if ((uint)length > (uint)data.Length) throw new ArgumentOutOfRangeException(nameof(length));
        Data = data;
        Length = length;
    }

    internal ref float this[int i] => ref Data[i];
    internal Span<float> Span => Data.AsSpan(0, Length);
    public static implicit operator Tensor(float[] data) => new(data, data.Length);
}

internal sealed partial class Weights
{
    internal Tensor Temporary(int length, bool clear = false)
    {
        int capacity = current == offline && length is > 1024 and <= 8388608
            ? (int)BitOperations.RoundUpToPowerOf2((uint)length) : length;
        var buffer = Rent(capacity);
        if (clear) buffer.AsSpan(0, length).Clear();
        return new(buffer, length);
    }

    internal void Return(Tensor tensor) => Return(tensor.Data);

    internal Tensor Project(string name, Tensor input)
    {
        if (!layers.TryGetValue(name, out var layer)) layer = Resolve(name);
        if (input.Length % layer.K != 0) throw new InvalidDataException(name);
        var output = Temporary(checked(input.Length / layer.K * layer.N));
        Multiply(layer, input, output, -1);
        return output;
    }
}
