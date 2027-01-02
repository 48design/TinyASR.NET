using TinyAsr;

internal static class HardwareTests
{
    internal static void Run(string modelPath, float[] pcm)
    {
        var clip = pcm.AsSpan(0, Math.Min(pcm.Length, 48_000));
        string baseline;
        using (var single = new Recognizer(modelPath))
        {
            if (single.ThreadSelections.Count != 0) throw new Exception("Unexpected tuning on the default constructor.");
            baseline = single.Transcribe(clip);
        }

        DeviceBlockTests.Run(modelPath, clip, baseline);

        var bad = new BrokenDevice();
        using var tuned = new Recognizer(modelPath, "de", new HardwareOptions
        {
            MaxThreads = 2,
            Accelerator = bad,
            MinimumDeviceOperations = 0
        });
        if (tuned.ThreadSelections.Count != 3 ||
            tuned.ThreadSelections.Any(t => t.Threads is < 1 or > 2 || t.SelectedMicroseconds > t.SerialMicroseconds))
            throw new Exception("Invalid tuning results.");
        if (tuned.Transcribe(clip) != baseline || tuned.AcceleratorError == null || tuned.AcceleratedProjections != 0 ||
            bad.Uploads == 0 || bad.Releases != bad.Uploads || bad.Calls != 1)
            throw new Exception("Silent device corruption or missing fallback.");
        if (tuned.Transcribe(clip) != baseline || bad.Calls != 1)
            throw new Exception("Device was used after verification failed.");
        Console.WriteLine("Thread tuning and device verification with CPU recovery passed.");
    }

    sealed class BrokenDevice : IInt4Accelerator
    {
        public int Uploads, Releases, Calls;
        public string Name => "Invalid projection test";

        public IDeviceMatrix Upload(int outputs, int inputs, int group, ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales)
        {
            Uploads++;
            return new BrokenMatrix(this);
        }

        sealed class BrokenMatrix(BrokenDevice parent) : IDeviceMatrix
        {
            public void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> bias, Span<float> output)
            {
                parent.Calls++;
                output.Fill(float.NaN);
            }

            public void Dispose() => parent.Releases++;
        }
    }
}
