using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;

namespace TinyAsr.Gpu;

/// <summary>Optional synchronous CUDA backend. Keep alive until all associated recognizers have been disposed.</summary>
public sealed class IlgpuAccelerator : IInt4Accelerator, IDisposable
{
    readonly Context context;
    readonly Accelerator device;
    readonly Action<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>> quantize;
    readonly Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<float>, int, int> multiply;
    MemoryBuffer1D<float, Stride1D.Dense>? inputBuffer, activationScales, outputBuffer;
    MemoryBuffer1D<int, Stride1D.Dense>? activationCodes;
    bool disposed;
    readonly object gate = new();

    public string Name => device.Name;

    IlgpuAccelerator(bool simulate, int deviceIndex)
    {
        context = Context.Create(builder =>
        {
            if (simulate) builder.CPU();
            else builder.Cuda();
        });
        try
        {
            device = simulate ? context.CreateCPUAccelerator(0) : context.CreateCudaAccelerator(deviceIndex);
            quantize = device.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>>(Quantize);
            multiply = device.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<float>, int, int>(Multiply);
        }
        catch
        {
            device?.Dispose();
            context.Dispose();
            throw;
        }
    }

    /// <summary>Returns null and an explanation if CUDA initialization or kernel compilation failed.</summary>
    public static IlgpuAccelerator? TryCreateCuda(out string? error, int deviceIndex = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(deviceIndex);
        error = null;
        try { return new(false, deviceIndex); }
        catch (Exception ex) { error = ex.Message; return null; }
    }

    internal static IlgpuAccelerator Simulate() => new(true, 0);

    // One thread quantizes a 64-value group. Four signed bytes share a 32-bit word.
    static void Quantize(Index1D index, ArrayView<float> x, ArrayView<int> codes, ArrayView<float> scales)
    {
        int start = index.X * 64;
        float max = 0;
        for (int j = 0; j < 64; j++)
        {
            float a = x[start + j];
            float abs = a < 0 ? -a : a;
            if (abs > max) max = abs;
        }
        float inv = max == 0 ? 0f : 127f / max;
        scales[index.X] = max / 127f;
        for (int j = 0; j < 64; j += 4)
        {
            int packed = 0;
            for (int b = 0; b < 4; b++)
            {
                float v = x[start + j + b] * inv;
                int q = (int)(v + (v < 0 ? -.5f : .5f));
                packed |= (q & 255) << (b * 8);
            }
            codes[(start + j) / 4] = packed;
        }
    }

    // One output per thread. Adjacent columns read adjacent packed INT4 weights.
    static void Multiply(Index1D index, ArrayView<int> codes, ArrayView<float> inputScale,
        ArrayView<int> weights, ArrayView<float> scales, ArrayView<float> y, int n, int groups)
    {
        int row = index.X / n, col = index.X % n;
        float sum = 0;
        for (int g = 0; g < groups; g++)
        {
            int dot = 0;
            for (int p = 0; p < 8; p++)
            {
                int w = weights[(g * 8 + p) * n + col];
                int x = (row * groups + g) * 16 + 2 * p;
                int lo = codes[x], hi = codes[x + 1];
                for (int b = 0; b < 4; b++)
                {
                    int q0 = (lo << (24 - b * 8)) >> 24;
                    int q1 = (hi << (24 - b * 8)) >> 24;
                    dot += q0 * (((w >> (4 * b)) & 15) - 8);
                    dot += q1 * (((w >> (16 + 4 * b)) & 15) - 8);
                }
            }
            sum += dot * (inputScale[row * groups + g] * scales[g * n + col]);
        }
        y[index.X] = sum;
    }

    public IDeviceMatrix Upload(int outputs, int inputs, int group, ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales)
    {
        if (group != 64 || inputs <= 0 || inputs % 64 != 0 || outputs <= 0 ||
            (long)outputs * inputs != codes.Length || scales.Length != codes.Length / 64 ||
            codes.ContainsAnyExceptInRange((sbyte)-8, (sbyte)7))
            throw new ArgumentException("Expected 64-value INT4 groups and matching scales.");

        var data = new int[codes.Length / 8];
        var factors = new float[scales.Length];
        for (int j = 0; j < outputs; j++)
        {
            for (int c = 0; c < inputs; c += 8)
            {
                int packed = 0;
                for (int i = 0; i < 8; i++) packed |= (codes[j * inputs + c + i] + 8) << (i * 4);
                data[c / 8 * outputs + j] = packed;
            }
            for (int g = 0; g < inputs / 64; g++)
                factors[g * outputs + j] = scales[j * (inputs / 64) + g];
        }
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            var w = device.Allocate1D(data);
            try { return new Matrix(this, outputs, inputs, w, device.Allocate1D(factors)); }
            catch { w.Dispose(); throw; }
        }
    }

    sealed class Matrix(IlgpuAccelerator owner, int n, int k, MemoryBuffer1D<int, Stride1D.Dense> weights,
        MemoryBuffer1D<float, Stride1D.Dense> scales) : IDeviceMatrix
    {
        bool released;
        public void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> bias, Span<float> output)
        {
            if (input.IsEmpty || input.Length % k != 0 || (long)input.Length / k * n != output.Length ||
                (!bias.IsEmpty && bias.Length != n) || output.Overlaps(bias) || output.Overlaps(input))
                throw new ArgumentException("Invalid projection buffers.");
            lock (owner.gate)
            {
                ObjectDisposedException.ThrowIf(released || owner.disposed, this);
                owner.Run(input, output, weights.View, scales.View, n, k);
            }
            if (!bias.IsEmpty)
                for (int j = 0; j < output.Length; j += n)
                    for (int i = 0; i < n; i++) output[j + i] += bias[i];
        }

        public void Dispose()
        {
            lock (owner.gate)
            {
                if (released) return;
                released = true;
                weights.Dispose();
                scales.Dispose();
            }
        }
    }

    MemoryBuffer1D<T, Stride1D.Dense> Ensure<T>(ref MemoryBuffer1D<T, Stride1D.Dense>? buffer, int length) where T : unmanaged
    {
        if (buffer != null && buffer.Length >= length) return buffer;
        buffer?.Dispose();
        buffer = null;
        return buffer = device.Allocate1D<T>(length);
    }

    void Run(ReadOnlySpan<float> input, Span<float> output, ArrayView<int> weights, ArrayView<float> scales, int n, int k)
    {
        var x = Ensure(ref inputBuffer, input.Length);
        var q = Ensure(ref activationCodes, input.Length / 4);
        var f = Ensure(ref activationScales, input.Length / 64);
        var y = Ensure(ref outputBuffer, output.Length);
        x.View.SubView(0, input.Length).CopyFromCPU(device.DefaultStream, input);
        quantize(input.Length / 64, x.View, q.View, f.View);
        multiply(output.Length, q.View, f.View, weights, scales, y.View, n, k / 64);
        y.View.SubView(0, output.Length).CopyToCPU(device.DefaultStream, output);
    }

    public void Dispose()
    {
        lock (gate)
        {
            if (disposed) return;
            disposed = true;
            inputBuffer?.Dispose();
            activationScales?.Dispose();
            activationCodes?.Dispose();
            outputBuffer?.Dispose();
            device.Dispose();
            context.Dispose();
        }
    }
}
