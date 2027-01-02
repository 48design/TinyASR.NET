using System.Diagnostics;
using System.Numerics;
using TinyAsr.Int4;

namespace TinyAsr;

/// <summary>Optional synchronous backend. The caller owns the accelerator and the recognizer owns the uploaded matrices.</summary>
public interface IInt4Accelerator
{
    string Name { get; }
    IDeviceMatrix Upload(int outputs, int inputs, int group, ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales);
}

public interface IDeviceMatrix : IDisposable
{
    /// <summary>Compute A × Wᵀ with grouped activation quantization and optional bias. Finish all writes before returning.</summary>
    void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> bias, Span<float> output);
}

public sealed record HardwareOptions
{
    public int MaxThreads { get; init; } = Math.Min(8, Environment.ProcessorCount);
    public bool AutoTune { get; init; } = true;
    public ParallelFor? Scheduler { get; init; }
    public IInt4Accelerator? Accelerator { get; init; }
    public long MinimumDeviceOperations { get; init; } = 64L * 1024 * 1024;
    /// <summary>Allow paired Zipformer projections to stay on the device when supported.</summary>
    public bool UseFeedForwardBlocks { get; init; } = true;
    public bool RequireDeviceSpeedup { get; init; } = true;
}

public readonly record struct ThreadSelection(int Rows, int Threads, double SerialMicroseconds, double SelectedMicroseconds);

public sealed partial class Recognizer
{
    public Recognizer(string modelPath, string language, HardwareOptions hardware)
        : this(new Weights(modelPath, (hardware ?? throw new ArgumentNullException(nameof(hardware))).MaxThreads, hardware), language)
    {
        try { weights.Tune(); }
        catch { Dispose(); throw; }
    }

    public IReadOnlyList<ThreadSelection> ThreadSelections => weights.Selections;
    public string? AcceleratorError => weights.DeviceError;
    /// <summary>Results used in inference. A feed-forward block counts as two projections.</summary>
    public long AcceleratedProjections => weights.DeviceCalls;
    public long AcceleratedFeedForwardBlocks => weights.BlockCalls;
    public IReadOnlyList<DeviceSelection> DeviceSelections => weights.DeviceSelections;
}

internal sealed partial class Weights
{
    HardwareOptions? options;
    ThreadSelection[]? plan;
    internal IReadOnlyList<ThreadSelection> Selections { get; private set; } = Array.Empty<ThreadSelection>();
    internal string? DeviceError { get; private set; }
    internal long DeviceCalls { get; private set; }
    internal long BlockCalls { get; private set; }
    internal bool HasFeedForward => feedForward != null;
    IFeedForwardAccelerator? feedForward;

    sealed class DeviceMatrix(IDeviceMatrix matrix)
    {
        internal readonly IDeviceMatrix Matrix = matrix;
        internal bool Verified;
        internal bool BlockVerified;
    }
    Dictionary<Int4Matrix, DeviceMatrix>? devices;

    void ConfigureHardware(HardwareOptions? hardware)
    {
        if (hardware == null) return;
        ArgumentOutOfRangeException.ThrowIfNegative(hardware.MinimumDeviceOperations);
        options = hardware;
        HostParallelFor = hardware.Scheduler;
        if (hardware.Accelerator != null)
        {
            devices = [];
            if (hardware.RequireDeviceSpeedup) { decisions = []; measurements = []; }
        }
        if (hardware.UseFeedForwardBlocks) feedForward = hardware.Accelerator as IFeedForwardAccelerator;
    }

    void RegisterDevice(Int4Matrix matrix, int n, int k, int group, ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales)
    {
        if (devices == null) return;
        try { devices.Add(matrix, new(options!.Accelerator!.Upload(n, k, group, codes, scales))); }
        catch (Exception ex) { DisableDevice(ex); }
    }

    void DisableDevice(Exception error)
    {
        DeviceError = error.Message;
        DisposeDevice();
    }

    void DisposeDevice()
    {
        if (devices == null) return;
        var entries = devices;
        devices = null;
        feedForward = null;
        foreach (var entry in entries.Values)
        {
            try { entry.Matrix.Dispose(); }
            catch (Exception ex) { DeviceError ??= ex.Message; }
        }
    }

    bool TryDevice(in Projection layer, Tensor input, Tensor result, int rows)
    {
        if (devices == null || rows <= 0 || (long)input.Length * layer.N < options!.MinimumDeviceOperations ||
            !devices.TryGetValue(layer.Int4!, out var item)) return false;

        var operation = new DeviceWork(layer, item, default, null);
        return TryRun(operation, input, result, rows, ref item.Verified);
    }

    internal bool TryFeedForward(ProjectionKeys keys, Tensor x)
    {
        if (!layers.TryGetValue(keys.Input, out var first)) first = Resolve(keys.Input);
        if (first.Int4 == null || x.Length == 0 || (long)x.Length * first.N < options!.MinimumDeviceOperations)
            return false;
        if (!layers.TryGetValue(keys.Output, out var last)) last = Resolve(keys.Output);
        if (last.Int4 == null || first.N != last.K || first.K != last.N || x.Length % first.K != 0 ||
            !devices!.TryGetValue(first.Int4, out var a) || !devices.TryGetValue(last.Int4, out var b))
            return false;

        // The residual stays untouched until both projections and the readback succeed.
        var work = new DeviceWork(first, a, last, b);
        int rows = x.Length / first.K;
        var result = Temporary(x.Length);
        try
        {
            if (!TryRun(work, x, result, rows, ref a.BlockVerified))
                RunHost(work, x, result, rows);
            result.Span.CopyTo(x.Span);
            return true;
        }
        finally { Return(result); }
    }

    readonly record struct DeviceWork(Projection First, DeviceMatrix A, Projection Last, DeviceMatrix? B);
    readonly record struct Shape(int Inputs, int Outputs, int RowBand, bool Block, bool Streaming);

    const int CalibrationLimit = 24;
    Dictionary<Shape, bool>? decisions;
    List<DeviceSelection>? measurements;
    long calibrationTicks;
    internal IReadOnlyList<DeviceSelection> DeviceSelections => measurements is null ? Array.Empty<DeviceSelection>() : measurements;

    bool TryRun(in DeviceWork work, Tensor x, Tensor y, int rows, ref bool verified)
    {
        var shape = new Shape(work.First.K, work.First.N, BitOperations.Log2((uint)rows),
            work.B != null, current == streaming);
        bool calibrate = false;
        if (options!.RequireDeviceSpeedup)
        {
            if (decisions!.TryGetValue(shape, out bool faster))
            {
                if (!faster) return false;
            }
            else
            {
                if (decisions.Count >= CalibrationLimit || calibrationTicks >= Stopwatch.Frequency / 2)
                    return false;
                calibrate = true;
            }
        }

        if (verified && !calibrate)
        {
            if (!Execute(work, x, y)) return false;
            DeviceCalls++;
            if (work.B != null) { BlockCalls++; DeviceCalls++; }
            return true;
        }

        // Match every new matrix against its own CPU reference. Only performance decisions
        // are shared between equal shapes. Never time the first device or CPU invocation.
        RunHost(work, x, y, rows);
        var trial = Temporary(y.Length);
        try
        {
            if (!Execute(work, x, trial) || !Matches(y, trial)) return true;
            verified = true;
            if (calibrate) Calibrate(work, shape, x, y, trial, rows);
            return true;
        }
        finally { Return(trial); }
    }

    bool Execute(in DeviceWork work, Tensor x, Tensor y)
    {
        try
        {
            if (work.B == null) work.A.Matrix.Multiply(x.Span, work.First.Bias, y.Span);
            else feedForward!.FeedForward(work.A.Matrix, work.B.Matrix, x.Span,
                work.First.Bias, work.Last.Bias, y.Span);
            return true;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            DisableDevice(ex);
            return false;
        }
    }

    bool Matches(Tensor cpu, Tensor device)
    {
        for (int i = 0; i < cpu.Length; i++)
            if (!float.IsFinite(cpu[i]) || !float.IsFinite(device[i]) ||
                MathF.Abs(device[i] - cpu[i]) > 1e-5f * (1f + MathF.Abs(cpu[i])))
            {
                DisableDevice(new InvalidDataException($"Device result differed from CPU at {i}: {device[i]} vs {cpu[i]}."));
                return false;
            }
        return true;
    }

    void HostProjection(in Projection layer, Tensor input, Tensor output, int rows)
    {
        if (SplitRows(rows, layer.N, layer.K)) MultiplyRows(layer, input.Data, output.Data, rows);
        else layer.Int4!.Multiply(input.Span, layer.Bias, output.Span, buffers[layer.K]);
    }

    void RunHost(in DeviceWork work, Tensor input, Tensor output, int rows)
    {
        if (work.B == null)
        {
            HostProjection(work.First, input, output, rows);
            return;
        }
        var hidden = Temporary(checked(rows * work.First.N));
        try
        {
            HostProjection(work.First, input, hidden, rows);
            HostProjection(work.Last, Encoder.Swoosh(hidden), output, rows);
            Encoder.Add(output, input);
        }
        finally { Return(hidden); }
    }

    void Calibrate(in DeviceWork work, Shape shape, Tensor x, Tensor cpu, Tensor device, int rows)
    {
        long start = Stopwatch.GetTimestamp();
        Span<long> hostSamples = stackalloc long[3], deviceSamples = stackalloc long[3];
        for (int i = 0; i < 3; i++)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                long t = Stopwatch.GetTimestamp();
                if (pass == (i & 1))
                {
                    RunHost(work, x, cpu, rows);
                    hostSamples[i] = Stopwatch.GetTimestamp() - t;
                }
                else
                {
                    if (!Execute(work, x, device)) return;
                    deviceSamples[i] = Stopwatch.GetTimestamp() - t;
                }
            }
            if (!Matches(cpu, device)) return;
        }
        hostSamples.Sort();
        deviceSamples.Sort();
        bool use = deviceSamples[1] < hostSamples[1] * .95;
        decisions!.Add(shape, use);
        double us = 1e6 / Stopwatch.Frequency;
        measurements!.Add(new(shape.Inputs, shape.Outputs, rows, shape.Block, shape.Streaming,
            hostSamples[1] * us, deviceSamples[1] * us, use));
        calibrationTicks += Stopwatch.GetTimestamp() - start;
    }
}

/// <summary>Median of three warm comparisons for a shape and power-of-two row range.</summary>
public readonly record struct DeviceSelection(int Inputs, int Outputs, int SampleRows, bool FeedForward,
    bool Streaming, double CpuMicroseconds, double DeviceMicroseconds, bool Selected);
