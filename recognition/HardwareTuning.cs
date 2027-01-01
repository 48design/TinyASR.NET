using System.Diagnostics;
using TinyAsr.Int4;

namespace TinyAsr;

internal sealed partial class Weights
{
    int TuneThreads(int rows, int n, int k)
    {
        if (rows < 16 || (long)rows * n * k < 1_048_576) return 1;
        int choice = rows < 64 ? 0 : rows < 256 ? 1 : 2;
        return Math.Min(plan![choice].Threads, rows / 8);
    }

    internal void Tune()
    {
        if (options?.AutoTune != true || plan != null || maxThreads <= 1 || packed.Count == 0) return;
        // A real model layer, with bounded representative activation lengths.
        string key = packed.Keys.MinBy(name =>
        {
            var (rows, cols) = shapes[name];
            return Math.Abs(rows - 512) + Math.Abs(cols - 256);
        })!;
        var (n, k) = shapes[key];
        if (k > 4096 || n > 4096 || (long)n * k > 2_097_152) return;
        var matrix = packed[key];
        var layer = new Projection(n, k, null, null, matrix, null, null);
        int[] sizes = [32, 128, 512];
        var selections = new ThreadSelection[sizes.Length];
        for (int size = 0; size < sizes.Length; size++)
        {
            int rows = sizes[size];
            var input = new float[rows * k];
            var expected = new float[rows * n];
            var output = new float[rows * n];
            var random = new Random(11);
            for (int j = 0; j < input.Length; j++) input[j] = 2f * random.NextSingle() - 1f;
            matrix.Multiply(input, [], expected, buffers[k]);
            int max = Math.Min(maxThreads, rows / 8);
            List<int> counts = [1];
            for (int p = 2; p < max; p *= 2) counts.Add(p);
            if (max > 1) counts.Add(max);
            long[][] samples = counts.Select(_ => new long[5]).ToArray();

            // Warm each path, then rotate order to reduce bias from changing load.
            for (int round = -1; round < 5; round++)
                for (int i = 0; i < counts.Count; i++)
                {
                    int slot = (i + round + 1) % counts.Count, count = counts[slot];
                    long start = Stopwatch.GetTimestamp();
                    if (count == 1) matrix.Multiply(input, [], output, buffers[k]);
                    else MultiplyRows(layer, input, output, rows, count);
                    long elapsed = Stopwatch.GetTimestamp() - start;
                    if (round >= 0) samples[slot][round] = elapsed;
                    else if (!expected.AsSpan().SequenceEqual(output))
                        throw new InvalidOperationException("Parallel projection differed from the single-thread output.");
                }

            foreach (var times in samples) Array.Sort(times);
            int best = 0;
            for (int i = 1; i < counts.Count; i++)
                if (samples[i][2] < samples[best][2] * 0.90) best = i;
            double us = 1e6 / Stopwatch.Frequency;
            selections[size] = new(rows, counts[best], samples[0][2] * us, samples[best][2] * us);
        }
        plan = selections;
        Selections = Array.AsReadOnly(selections);
    }
}
