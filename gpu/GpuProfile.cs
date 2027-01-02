using ILGPU.Runtime;

namespace TinyAsr.Gpu;

public readonly record struct GpuShape(int Rows, int Inputs, int Outputs, string Operation, long Calls,
    double QuantizeMs, double MultiplyMs);

/// <summary>Activation transfers exclude weights and biases. Memory counts backend allocations only.
/// Kernel times use stream markers. Transfers and explicit waits use the host clock.</summary>
public sealed record GpuProfile(bool Profiling, bool Packed, long FeedForwardCalls, long ProjectionCalls,
    long UploadCalls, long DownloadCalls, long UploadBytes, long DownloadBytes, long KernelLaunches,
    long ResidentBytes, long PeakResidentBytes, long WeightBytes, long BiasBytes, long Allocations,
    double InitializationMs, double InferenceMs, double HostWaitMs, double UploadMs, double DownloadMs,
    double QuantizeMs, double MultiplyMs, GpuShape[] Shapes);

public sealed partial class IlgpuAccelerator
{
    readonly Counters counters;

    /// <summary>All completed accelerator work including verification and calibration, since the last reset.</summary>
    public GpuProfile GetProfile()
    {
        lock (gate) return counters.Snapshot();
    }

    /// <summary>Start a new measurement window, retaining initialization time and current device memory.</summary>
    public void ResetProfile()
    {
        lock (gate) counters.Reset();
    }

    sealed class Counters(bool profile, bool packed)
    {
        readonly Dictionary<(int Rows, int K, int N, int Mode), GpuShape> shapes = [];
        internal readonly bool Profiling = profile;
        internal long ResidentBytes, WeightBytes, BiasBytes;
        internal double InitializationMs, InferenceMs, HostWaitMs, UploadMs, DownloadMs;
        long blocks, calls, uploadBytes, downloadBytes, peak, allocations;
        double quantizeMs, multiplyMs;

        internal void Allocate(long bytes, int count = 1)
        {
            allocations += count;
            ResidentBytes += bytes;
            peak = Math.Max(peak, ResidentBytes);
        }

        internal void Count(int inputLength, int outputLength, bool block)
        {
            if (block) blocks++;
            calls++;
            uploadBytes += (long)inputLength * sizeof(float);
            downloadBytes += (long)outputLength * sizeof(float);
        }

        internal void Record(int rows, int k, int n, int mode, ProfilingMarker start,
            ProfilingMarker quantized, ProfilingMarker projected)
        {
            double q = (quantized - start).TotalMilliseconds;
            double m = (projected - quantized).TotalMilliseconds;
            quantizeMs += q;
            multiplyMs += m;
            var key = (rows, k, n, mode);
            shapes.TryGetValue(key, out var previous);
            string operation = mode switch { Activate => "Swoosh", AddResidual => "Residual", _ => "Linear" };
            shapes[key] = new(rows, k, n, operation, previous.Calls + 1,
                previous.QuantizeMs + q, previous.MultiplyMs + m);
        }

        internal void Reset()
        {
            blocks = calls = uploadBytes = downloadBytes = allocations = 0;
            InferenceMs = HostWaitMs = UploadMs = DownloadMs = quantizeMs = multiplyMs = 0;
            peak = ResidentBytes;
            shapes.Clear();
        }

        internal GpuProfile Snapshot() => new(Profiling, packed, blocks, calls + blocks,
            calls, calls, uploadBytes, downloadBytes, 2 * (calls + blocks),
            ResidentBytes, peak, WeightBytes, BiasBytes, allocations,
            InitializationMs, InferenceMs, HostWaitMs, UploadMs, DownloadMs, quantizeMs, multiplyMs,
            shapes.Values.OrderByDescending(s => s.QuantizeMs + s.MultiplyMs).ToArray());
    }
}
