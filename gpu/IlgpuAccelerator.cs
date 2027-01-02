using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Floats = ILGPU.Runtime.MemoryBuffer1D<float, ILGPU.Stride1D.Dense>;
using Integers = ILGPU.Runtime.MemoryBuffer1D<int, ILGPU.Stride1D.Dense>;

namespace TinyAsr.Gpu;

/// <summary>Keep alive until all associated recognizers have been disposed.</summary>
public sealed partial class IlgpuAccelerator : IFeedForwardAccelerator, IDisposable
{
    readonly Context context;
    readonly Accelerator device;
    readonly Action<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>>? quantize;
    readonly Action<KernelConfig, ArrayView<float>, ArrayView<int>, ArrayView<float>, int>? quantizeWarp;
    readonly Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<float>,
        int, int, ArrayView<float>, ArrayView<float>, int> multiply;
    Floats? inputBuffer, activationScales, hiddenBuffer, outputBuffer;
    Integers? activationCodes;
    bool disposed;
    readonly object gate = new();

    public string Name => device.Name;

    IlgpuAccelerator(bool simulate, int deviceIndex, bool profile, bool packed)
    {
        long start = Stopwatch.GetTimestamp();
        counters = new(profile, packed);
        context = Context.Create(builder =>
        {
            if (simulate && packed) builder.CPU(new CPUDevice(32, 1, 1));
            else if (simulate) builder.CPU();
            else builder.Cuda();
            builder.Optimize(OptimizationLevel.O2);
            if (profile) builder.Profiling();
        });
        try
        {
            device = simulate ? context.CreateCPUAccelerator(0) : context.CreateCudaAccelerator(deviceIndex);
            if (packed)
            {
                if (device.WarpSize != 32 || device is CudaAccelerator cuda && cuda.Architecture < CudaArchitecture.SM_61)
                    throw new NotSupportedException("Packed kernels require CUDA compute capability 6.1 or later.");
                quantizeWarp = device.LoadStreamKernel<ArrayView<float>, ArrayView<int>, ArrayView<float>, int>(QuantizeWarp);
            }
            else quantize = device.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>>(Quantize);
            multiply = device.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>,
                ArrayView<float>, ArrayView<float>, int, int, ArrayView<float>, ArrayView<float>, int>(
                    packed ? MultiplyPacked : Multiply);
            counters.InitializationMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        catch
        {
            device?.Dispose();
            context.Dispose();
            throw;
        }
    }

    /// <summary>Returns null and an explanation if CUDA initialization or kernel compilation failed.</summary>
    public static IlgpuAccelerator? TryCreateCuda(out string? error, int deviceIndex = 0) =>
        TryCreateCuda(out error, deviceIndex, false);

    /// <summary>Profiling changes timing. Packed mode opts in to warp quantization and DP4A.</summary>
    public static IlgpuAccelerator? TryCreateCuda(out string? error, int deviceIndex, bool profile, bool packed = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(deviceIndex);
        error = null;
        try { return new(false, deviceIndex, profile, packed); }
        catch (Exception ex) { error = ex.Message; return null; }
    }

    internal static IlgpuAccelerator Simulate(bool profile = false, bool packed = false) => new(true, 0, profile, packed);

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
                for (int i = 0; i < 4; i++)
                {
                    int offset = j * inputs + c + i;
                    int pair = (codes[offset] & 15) | ((codes[offset + 4] & 15) << 4);
                    packed |= pair << (i * 8);
                }
                data[c / 8 * outputs + j] = packed;
            }
            for (int g = 0; g < inputs / 64; g++)
                factors[g * outputs + j] = scales[j * (inputs / 64) + g] / 16f;
        }
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            var w = device.Allocate1D(data);
            Floats? s = null;
            try
            {
                s = device.Allocate1D(factors);
                var matrix = new Matrix(this, outputs, inputs, w, s);
                counters.Allocate(w.LengthInBytes + s.LengthInBytes, 2);
                counters.WeightBytes += w.LengthInBytes + s.LengthInBytes;
                return matrix;
            }
            catch { w.Dispose(); s?.Dispose(); throw; }
        }
    }

    sealed class Matrix(IlgpuAccelerator owner, int n, int k, Integers weights, Floats scales) : IDeviceMatrix
    {
        internal readonly IlgpuAccelerator Owner = owner;
        internal readonly int N = n, K = k;
        internal readonly Integers Weights = weights;
        internal readonly Floats Scales = scales;
        internal bool Released;
        internal Bias Bias, RepeatedBias;

        public void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> bias, Span<float> output)
        {
            if (input.IsEmpty || input.Length % K != 0 || (long)input.Length / K * N != output.Length ||
                (!bias.IsEmpty && bias.Length != N) || output.Overlaps(bias) || output.Overlaps(input))
                throw new ArgumentException("Invalid projection buffers.");
            lock (Owner.gate)
            {
                ObjectDisposedException.ThrowIf(Released || Owner.disposed, this);
                Owner.Run(this, null, input, bias, default, output);
            }
        }

        public void Dispose()
        {
            lock (Owner.gate)
            {
                if (Released) return;
                Released = true;
                if (Owner.disposed) return;
                long bytes = Weights.LengthInBytes + Scales.LengthInBytes;
                Owner.counters.WeightBytes -= bytes;
                Owner.counters.ResidentBytes -= bytes;
                Bias.Free(Owner);
                RepeatedBias.Free(Owner);
                Weights.Dispose();
                Scales.Dispose();
            }
        }
    }

    struct Bias
    {
        float[]? cached;
        Floats? buffer;

        internal ArrayView<float> Get(IlgpuAccelerator owner, ReadOnlySpan<float> values)
        {
            if (values.IsEmpty) return default;
            if (buffer == null)
            {
                buffer = owner.device.Allocate1D<float>(values.Length);
                owner.counters.Allocate(buffer.LengthInBytes);
                owner.counters.BiasBytes += buffer.LengthInBytes;
            }
            // IDeviceMatrix callers may change or temporarily omit a bias.
            if (cached == null || !MemoryMarshal.AsBytes(values).SequenceEqual(MemoryMarshal.AsBytes(cached.AsSpan())))
            {
                var copy = cached ?? new float[values.Length];
                cached = null;
                buffer.View.CopyFromCPU(owner.device.DefaultStream, values);
                values.CopyTo(copy);
                cached = copy;
            }
            return buffer.View;
        }

        internal void Free(IlgpuAccelerator owner)
        {
            if (buffer == null) return;
            owner.counters.BiasBytes -= buffer.LengthInBytes;
            owner.counters.ResidentBytes -= buffer.LengthInBytes;
            buffer.Dispose();
            this = default;
        }
    }

    public void FeedForward(IDeviceMatrix inputProjection, IDeviceMatrix outputProjection, ReadOnlySpan<float> input,
        ReadOnlySpan<float> inputBias, ReadOnlySpan<float> outputBias, Span<float> result)
    {
        if (inputProjection is not Matrix a || outputProjection is not Matrix b || a.Owner != this || b.Owner != this ||
            a.N != b.K || a.K != b.N || input.IsEmpty || input.Length % a.K != 0 || result.Length != input.Length ||
            (!inputBias.IsEmpty && inputBias.Length != a.N) || (!outputBias.IsEmpty && outputBias.Length != b.N) ||
            result.Overlaps(input) || result.Overlaps(inputBias) || result.Overlaps(outputBias))
            throw new ArgumentException("Invalid feed-forward matrices or buffers.");
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed || a.Released || b.Released, this);
            Run(a, b, input, inputBias, outputBias, result);
        }
    }

    MemoryBuffer1D<T, Stride1D.Dense> Ensure<T>(ref MemoryBuffer1D<T, Stride1D.Dense>? buffer, int length) where T : unmanaged
    {
        if (buffer != null && buffer.Length >= length) return buffer;
        if (buffer != null)
        {
            counters.ResidentBytes -= buffer.LengthInBytes;
            buffer.Dispose();
            buffer = null;
        }
        buffer = device.Allocate1D<T>(length);
        counters.Allocate(buffer.LengthInBytes);
        return buffer;
    }

    void QuantizeInput(int groups, ArrayView<float> input)
    {
        if (quantizeWarp == null) quantize!(groups, input, activationCodes!.View, activationScales!.View);
        else
        {
            int warps = Math.Min(4, device.MaxNumThreadsPerGroup / 32);
            quantizeWarp(((groups + warps - 1) / warps, warps * 32), input, activationCodes!.View, activationScales!.View, groups);
        }
    }

    void Projection(Matrix matrix, ArrayView<float> bias, ArrayView<float> y, int rows, int mode) =>
        multiply(rows * matrix.N, activationCodes!.View, activationScales!.View, matrix.Weights.View, matrix.Scales.View,
            y, matrix.N, matrix.K / 64, bias, inputBuffer!.View, mode);

    void Run(Matrix a, Matrix? b, ReadOnlySpan<float> input, ReadOnlySpan<float> inputBias,
        ReadOnlySpan<float> outputBias, Span<float> output)
    {
        var stream = device.DefaultStream;
        bool profile = counters.Profiling;
        long start = profile ? Stopwatch.GetTimestamp() : 0;
        int rows = input.Length / a.K;
        int hidden = b == null ? 0 : checked(rows * a.N);
        int capacity = Math.Max(input.Length, hidden);
        var x = Ensure(ref inputBuffer, input.Length);
        var y = Ensure(ref outputBuffer, output.Length);
        Ensure(ref activationCodes, capacity / 4);
        Ensure(ref activationScales, capacity / 64);
        if (b != null) Ensure(ref hiddenBuffer, hidden);
        var biasA = a.Bias.Get(this, inputBias);
        var biasB = b == null ? default : b == a
            ? b.RepeatedBias.Get(this, outputBias) : b.Bias.Get(this, outputBias);

        long upload = profile ? Stopwatch.GetTimestamp() : 0;
        x.View.SubView(0, input.Length).CopyFromCPU(stream, input);
        long uploaded = profile ? Stopwatch.GetTimestamp() : 0;

        // Both projections use one stream. Reuse the code/scale buffers after
        // their last reader and retain the original input for the residual.
        using var begin = profile ? stream.AddProfilingMarker() : null;
        QuantizeInput(input.Length / 64, x.View);
        using var q1 = profile ? stream.AddProfilingMarker() : null;
        Projection(a, biasA, b == null ? y.View : hiddenBuffer!.View, rows, b == null ? Linear : Activate);
        using var p1 = profile ? stream.AddProfilingMarker() : null;
        if (b != null) QuantizeInput(hidden / 64, hiddenBuffer!.View);
        using var q2 = profile && b != null ? stream.AddProfilingMarker() : null;
        if (b != null) Projection(b, biasB, y.View, rows, AddResidual);
        using var p2 = profile && b != null ? stream.AddProfilingMarker() : null;

        long wait = profile ? Stopwatch.GetTimestamp() : 0;
        if (profile) (p2 ?? p1)!.Synchronize();
        long download = profile ? Stopwatch.GetTimestamp() : 0;
        y.View.SubView(0, output.Length).CopyToCPU(stream, output);
        counters.Count(input.Length, output.Length, b != null);
        if (profile)
        {
            long end = Stopwatch.GetTimestamp();
            counters.UploadMs += Stopwatch.GetElapsedTime(upload, uploaded).TotalMilliseconds;
            counters.DownloadMs += Stopwatch.GetElapsedTime(download, end).TotalMilliseconds;
            counters.HostWaitMs += Stopwatch.GetElapsedTime(wait, download).TotalMilliseconds;
            counters.InferenceMs += Stopwatch.GetElapsedTime(start, end).TotalMilliseconds;
            counters.Record(rows, a.K, a.N, b == null ? Linear : Activate, begin!, q1!, p1!);
            if (b != null) counters.Record(rows, b.K, b.N, AddResidual, p1!, q2!, p2!);
        }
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
            hiddenBuffer?.Dispose();
            outputBuffer?.Dispose();
            device.Dispose();
            context.Dispose();
            counters.WeightBytes = counters.BiasBytes = counters.ResidentBytes = 0;
        }
    }
}
