using TinyAsr.Int4;

namespace TinyAsr;

internal sealed partial class Weights
{
    readonly int maxThreads;
    readonly Dictionary<int, Int4Workspace[]> workers = [];

    // Keep reduction order unchanged by splitting only on complete rows.
    void MultiplyRows(Int4Matrix matrix, float[] x, float[]? bias, float[] y, int rows, int n, int k)
    {
        if (!workers.TryGetValue(k, out var team))
        {
            team = new Int4Workspace[maxThreads];
            for (int i = 0; i < team.Length; i++) team[i] = new Int4Workspace(k, 64);
            workers.Add(k, team);
        }
        int count = Math.Min(maxThreads, rows / 32);
        Parallel.For(0, count, i =>
        {
            int first = i * rows / count;
            int length = (i + 1) * rows / count - first;
            matrix.Multiply(x.AsSpan(first * k, length * k), bias, y.AsSpan(first * n, length * n), team[i]);
        });
    }
}
