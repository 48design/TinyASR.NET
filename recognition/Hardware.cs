using System.Diagnostics;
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
    public long AcceleratedProjections => weights.DeviceCalls;
}

internal sealed partial class Weights
{
    HardwareOptions? options;
    ThreadSelection[]? plan;
    internal IReadOnlyList<ThreadSelection> Selections { get; private set; } = Array.Empty<ThreadSelection>();
    internal string? DeviceError { get; private set; }
    internal long DeviceCalls { get; private set; }

    sealed class DeviceMatrix(IDeviceMatrix matrix)
    {
        internal readonly IDeviceMatrix Matrix = matrix;
        internal bool Verified;
        internal bool TooSlow;
    }
    Dictionary<Int4Matrix, DeviceMatrix>? devices;

    void ConfigureHardware(HardwareOptions? hardware)
    {
        if (hardware == null) return;
        ArgumentOutOfRangeException.ThrowIfNegative(hardware.MinimumDeviceOperations);
        options = hardware;
        HostParallelFor = hardware.Scheduler;
        if (hardware.Accelerator != null) devices = [];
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
        foreach (var entry in entries.Values)
        {
            try { entry.Matrix.Dispose(); }
            catch (Exception ex) { DeviceError ??= ex.Message; }
        }
    }

    bool TryDevice(Int4Matrix matrix, Tensor x, float[]? bias, Tensor y, int rows)
    {
        if (devices == null || rows <= 0 || (long)x.Length * (y.Length / rows) < options!.MinimumDeviceOperations ||
            !devices.TryGetValue(matrix, out var item) || item.TooSlow) return false;

        try
        {
            if (!item.Verified)
            {
                var scratch = Rent(y.Length);
                try
                {
                    long start = Stopwatch.GetTimestamp();
                    item.Matrix.Multiply(x.Span, bias, scratch);
                    long deviceTicks = Stopwatch.GetTimestamp() - start;
                    int k = x.Length / rows;
                    var layer = new Projection(y.Length / rows, k, bias, null, matrix, null, null);
                    start = Stopwatch.GetTimestamp();
                    if (SplitRows(rows, layer.N, k)) MultiplyRows(layer, x.Data, y.Data, rows);
                    else matrix.Multiply(x.Span, bias, y.Span, buffers[k]);
                    long cpuTicks = Stopwatch.GetTimestamp() - start;
                    for (int i = 0; i < y.Length; i++)
                        if (!float.IsFinite(scratch[i]) || MathF.Abs(scratch[i] - y[i]) > 1e-5f * (1f + MathF.Abs(y[i])))
                            throw new InvalidDataException("Device projection differed from the CPU reference.");
                    item.Verified = true;
                    item.TooSlow = options.RequireDeviceSpeedup && deviceTicks >= cpuTicks;
                    return true; // Keep the CPU reference for the first call.
                }
                finally { Return(scratch); }
            }
            item.Matrix.Multiply(x.Span, bias, y.Span);
            DeviceCalls++;
            return true;
        }
        catch (Exception ex)
        {
            DisableDevice(ex);
            return false; // CPU overwrites any partial output.
        }
    }
}
