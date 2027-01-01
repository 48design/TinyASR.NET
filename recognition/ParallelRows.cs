using System.Runtime.ExceptionServices;
using TinyAsr.Int4;

namespace TinyAsr;

/// <summary>
/// Synchronously invoke <paramref name="run"/> once per index in [0, count).
/// Work can run concurrently in any order. Join all tasks before returning or
/// throwing. Do not retain the callback or reenter the recognizer.
/// </summary>
public delegate void ParallelFor(int count, Action<int> run);

internal sealed partial class Weights
{
    readonly int maxThreads;
    readonly Dictionary<int, Int4Workspace[]> workers = [];
    internal ParallelFor? HostParallelFor { get; set; }

    bool SplitRows(int rows, int n, int k)
    {
        if (maxThreads == 1) return false;
        if (plan != null) return TuneThreads(rows, n, k) > 1;
        long work = (long)rows * n * k;
        return HostParallelFor == null ? rows >= 64 && work >= 4_194_304
                                       : rows >= 16 && work >= 1_048_576;
    }

    // Split complete rows only. Each concurrent task owns its output slice
    // and its own quantization workspace. Matrix weights remain read-only.
    void MultiplyRows(Projection layer, float[] x, float[] y, int rows, int calibrationThreads = 0)
    {
        int n = layer.N, k = layer.K;
        var host = HostParallelFor;
        int count = calibrationThreads > 0 ? calibrationThreads : plan != null ? TuneThreads(rows, n, k)
            : Math.Min(maxThreads, rows / (host == null ? 32 : 8));
        Int4Workspace[]? team = null;
        if (layer.Int4 != null && !workers.TryGetValue(k, out team))
        {
            team = new Int4Workspace[maxThreads];
            for (int i = 0; i < team.Length; i++) team[i] = new Int4Workspace(k, 64);
            workers.Add(k, team);
        }

        void Run(int i)
        {
            int first = (int)((long)i * rows / count);
            int end = (int)((long)(i + 1) * rows / count);
            if (layer.Int4 is { } matrix)
            {
                int length = end - first;
                matrix.Multiply(x.AsSpan(first * k, length * k), layer.Bias, y.AsSpan(first * n, length * n), team![i]);
            }
            else FloatRows(layer, x, y, first, end);
        }

        if (host == null) Parallel.For(0, count, Run);
        else new HostStep(count, Run).Dispatch(host);
    }

    static void FloatRows(Projection layer, float[] x, float[] y, int first, int end)
    {
        int n = layer.N, k = layer.K;
        var matrix = layer.Original!;
        var bias = layer.Bias;
        for (int i = first; i < end; i++)
            for (int j = 0; j < n; j++) y[i * n + j] = Dot(x, i * k, matrix, j * k, k) + (bias?[j] ?? 0);
    }

    // Never let a stale callback write into a buffer reused by a later pass.
    // The host can schedule at most 64 task indices per projection.
    sealed class HostStep(int count, Action<int> run)
    {
        readonly object gate = new();
        Action<int>? work = run;
        ulong claimed;
        int active, completed;
        ExceptionDispatchInfo? failure;

        internal void Dispatch(ParallelFor host)
        {
            bool complete;
            try { host(count, Invoke); }
            finally
            {
                lock (gate)
                {
                    work = null;
                    complete = completed == count;
                    while (active != 0) Monitor.Wait(gate);
                }
            }
            failure?.Throw();
            if (!complete) throw new InvalidOperationException("The scheduler returned before all tasks completed.");
        }

        void Invoke(int index)
        {
            Action<int> task;
            lock (gate)
            {
                task = work ?? throw new InvalidOperationException("This scheduler callback has expired.");
                if ((uint)index >= count || (claimed & (1UL << index)) != 0)
                {
                    var error = new InvalidOperationException("Each task index must run exactly once.");
                    failure ??= ExceptionDispatchInfo.Capture(error);
                    throw error;
                }
                claimed |= 1UL << index;
                active++;
            }
            try { task(index); }
            catch (Exception ex)
            {
                lock (gate) failure ??= ExceptionDispatchInfo.Capture(ex);
                throw;
            }
            finally
            {
                lock (gate)
                {
                    completed++;
                    if (--active == 0 && work == null) Monitor.Pulse(gate);
                }
            }
        }
    }
}
