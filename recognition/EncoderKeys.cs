namespace TinyAsr;

// Offline refreshes create short-lived encoders. Keep their lookup keys with the model.
internal sealed partial class Weights
{
    EncoderStackKeys[]? encoderKeys;
    internal EncoderStackKeys[] EncoderKeys => encoderKeys ??= CreateEncoderKeys();

    EncoderStackKeys[] CreateEncoderKeys()
    {
        var stacks = new EncoderStackKeys[6];
        for (int i = 0; i < stacks.Length; i++)
        {
            int count = Config[$"num_encoder_layers.{i}"];
            if ((uint)count > shapes.Count) throw new InvalidDataException("Invalid encoder layer count.");
            stacks[i] = new EncoderStackKeys(i, Config[$"encoder_dim.{i}"], Config[$"downsampling_factor.{i}"],
                Config[$"num_heads.{i}"], count);
        }
        return stacks;
    }
}

internal sealed class EncoderStackKeys
{
    internal readonly int Dimension, Downsample, Heads;
    internal readonly string DownsampleBias, OutputScale;
    internal readonly EncoderLayerKeys[] Layers;

    internal EncoderStackKeys(int index, int dimension, int downsample, int heads, int count)
    {
        Dimension = dimension;
        Downsample = downsample;
        Heads = heads;
        string prefix = $"encoder.encoders.{index}.";
        DownsampleBias = prefix + "downsample.bias";
        OutputScale = prefix + "out_combiner.bypass_scale";
        if (downsample != 1) prefix += "encoder.";
        Layers = new EncoderLayerKeys[count];
        for (int i = 0; i < count; i++) Layers[i] = new($"{prefix}layers.{i}.");
    }
}

internal sealed class EncoderLayerKeys(string prefix)
{
    internal readonly string Attention = prefix + "self_attn_weights.in_proj";
    internal readonly string Position = prefix + "self_attn_weights.linear_pos";
    internal readonly ProjectionKeys Feed1 = new(prefix + "feed_forward1");
    internal readonly ProjectionKeys Feed2 = new(prefix + "feed_forward2");
    internal readonly ProjectionKeys Feed3 = new(prefix + "feed_forward3");
    internal readonly ProjectionKeys Nonlinear = new(prefix + "nonlin_attention");
    internal readonly ProjectionKeys Attention1 = new(prefix + "self_attn1");
    internal readonly ProjectionKeys Attention2 = new(prefix + "self_attn2");
    internal readonly ConvolutionKeys Conv1 = new(prefix + "conv_module1");
    internal readonly ConvolutionKeys Conv2 = new(prefix + "conv_module2");
    internal readonly string MidScale = prefix + "bypass_mid.bypass_scale";
    internal readonly string Scale = prefix + "bypass.bypass_scale";
    internal readonly string NormBias = prefix + "norm.bias";
    internal readonly string NormScale = prefix + "norm.log_scale";
}

internal class ProjectionKeys(string prefix)
{
    internal readonly string Input = prefix + ".in_proj";
    internal readonly string Output = prefix + ".out_proj";
}

internal sealed class ConvolutionKeys(string prefix) : ProjectionKeys(prefix)
{
    internal readonly string CausalWeight = prefix + ".depthwise_conv.causal_conv.weight";
    internal readonly string CausalBias = prefix + ".depthwise_conv.causal_conv.bias";
    internal readonly string ChunkWeight = prefix + ".depthwise_conv.chunkwise_conv.weight";
    internal readonly string ChunkBias = prefix + ".depthwise_conv.chunkwise_conv.bias";
    internal readonly string ChunkScale = prefix + ".depthwise_conv.chunkwise_conv_scale";
}
