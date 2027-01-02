namespace TinyAsr;

/// <summary>Optional Zipformer feed-forward execution on matrices uploaded by this accelerator.</summary>
public interface IFeedForwardAccelerator : IInt4Accelerator
{
    /// <summary>
    /// Compute input + out(SwooshL(in(input))) with both projection biases.
    /// Input and result are distinct row-major buffers. Complete the result before returning.
    /// Implementations can queue operations and retain scratch tensors on the device.
    /// </summary>
    void FeedForward(IDeviceMatrix inputProjection, IDeviceMatrix outputProjection,
        ReadOnlySpan<float> input, ReadOnlySpan<float> inputBias, ReadOnlySpan<float> outputBias,
        Span<float> result);
}
