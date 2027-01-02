using System.Diagnostics;
using System.Runtime.InteropServices;
using TinyAsr;
using TinyAsr.Int4;
using TinyAsr.Benchmark;
using Encoder = TinyAsr.Encoder;

// Replays the actual device boundary using CPU math. There is no GPU timing claim.
internal static class DeviceBlockTests
{
    internal static void Run(string path, ReadOnlySpan<float> clip, string expected)
    {
        var replay = new Replay();
        var options = new HardwareOptions
        {
            Accelerator = replay, RequireDeviceSpeedup = false, MinimumDeviceOperations = 0,
            AutoTune = false, MaxThreads = 1
        };
        using (var model = new Recognizer(path, "de", options))
        {
            for (int i = 0; i < 2; i++)
                if (model.Transcribe(clip) != expected || model.AcceleratorError != null)
                    throw new Exception("Block result differed from CPU.");
            if (model.AcceleratedFeedForwardBlocks == 0 || model.AcceleratedProjections < 2 * model.AcceleratedFeedForwardBlocks)
                throw new Exception("Feed-forward path was not exercised.");

            replay.Cancel = true;
            try { model.Transcribe(clip); throw new Exception("Cancellation was swallowed."); }
            catch (OperationCanceledException) { }
            replay.Cancel = false;
            if (model.AcceleratorError != null || model.Transcribe(clip) != expected)
                throw new Exception("Interrupted block damaged recognizer state.");

            replay.Fail = true;
            if (model.Transcribe(clip) != expected || model.AcceleratorError == null || replay.Uploads != replay.Releases)
                throw new Exception("Partial block leaked into the residual or cleanup failed.");
            if (model.Transcribe(clip) != expected) throw new Exception("Fallback is not persistent.");
        }
        var invalid = new Replay { Corrupt = true };
        using (var model = new Recognizer(path, "de", options with { Accelerator = invalid }))
        {
            if (model.Transcribe(clip) != expected || model.AcceleratorError == null || invalid.Blocks != 1)
                throw new Exception("First block was not checked.");
        }

        var gate = new Replay();
        using (var model = new Recognizer(path, "de", options with { Accelerator = gate, RequireDeviceSpeedup = true }))
        {
            if (model.Transcribe(clip) != expected || model.AcceleratorError != null)
                throw new Exception("Device calibration changed the transcript.");
            int count = model.DeviceSelections.Count;
            if (count is < 1 or > 24 || !model.DeviceSelections.Any(t => t.FeedForward))
                throw new Exception("Calibration did not cover feed-forward blocks.");
            if (model.Transcribe(clip) != expected || count != model.DeviceSelections.Count)
                throw new Exception("Decision was not cached.");
            foreach (var t in model.DeviceSelections)
                if (t.Selected != (t.DeviceMicroseconds < .95 * t.CpuMicroseconds))
                    throw new Exception("Speed gate mismatch.");
        }
        if (gate.Uploads != gate.Releases || invalid.Uploads != invalid.Releases)
            throw new Exception("Device matrix leak.");
        Console.WriteLine("Feed-forward verification, staged failure, CPU recovery and shape calibration passed.");
    }

    internal static void Trace(string cache, string modeName = "offline", bool fixedClock = false)
    {
        var files = Directory.GetFiles(cache, "*.pcm").Order(StringComparer.Ordinal).ToArray();
        if (files.Length == 0) throw new ArgumentException("Expected PCM files in the benchmark cache.");
        var clips = files.Select(f => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(f)).ToArray()).ToArray();
        var vad = Path.Combine(cache, "silero_vad.onnx");
        var detector = new SpeechDetector(vad);
        var live = new LiveOptions
        {
            DecodeRtf = fixedClock ? .25 : null,
            BeamWidth = 4, FastFinish = modeName == "fast",
            RefreshInterval = TimeSpan.FromMilliseconds(modeName == "fast" ? 3200 : 320)
        };
        var modelPath = Path.Combine(cache, "fr-de.tzf");
        string[] original = new string[files.Length];
        Console.WriteLine("path\tclip\tprojections\tblocks\tboundary_calls\tboundary_bytes" +
            (fixedClock ? "" : "\thost_us\teligible_cpu_us\tblock_cpu_us"));
        foreach (var mode in new[] { "host", "projection", "block" })
        {
            var replay = new Replay();
            using var model = new Recognizer(modelPath, "de", new HardwareOptions
            {
                Accelerator = mode == "host" ? null : replay,
                RequireDeviceSpeedup = false, UseFeedForwardBlocks = mode == "block",
                MinimumDeviceOperations = 16L * 1024 * 1024, MaxThreads = 1, AutoTune = false
            });
            string Text(int index) => modeName != "offline"
                ? LiveMeasurement.Measure(model.StartLive(vad, live), clips[index]).Text
                : string.Join(" ", model.TranscribeRecording(clips[index], detector, 4).Select(s => s.Text));
            // Cover all shapes before counting. Include verification calls in the boundary counts, if any.
            _ = Text(Array.IndexOf(clips, clips.MaxBy(c => c.Length)!));
            for (int i = 0; i < files.Length; i++)
            {
                replay.Reset();
                long start = Stopwatch.GetTimestamp();
                string text = Text(i);
                long us = Stopwatch.GetElapsedTime(start).Ticks / 10;
                if (mode == "host") original[i] = text;
                if (modeName != "offline" && original[i] != text)
                    Console.Error.WriteLine($"Adaptive transcript changed in {mode} for {Path.GetFileName(files[i])}");
                if (((fixedClock || modeName == "offline") && original[i] != text) || model.AcceleratorError != null || (mode == "block" && replay.Blocks == 0))
                    throw new Exception($"Invalid comparison for {files[i]}");
                Console.WriteLine($"{mode}\t{Path.GetFileNameWithoutExtension(files[i])}\t{replay.Calls + 2 * replay.Blocks}\t{replay.Blocks}\t{2 * (replay.Calls + replay.Blocks)}\t{replay.Bytes}" +
                    (fixedClock ? "" : $"\t{us}\t{replay.Microseconds}\t{replay.BlockMicroseconds}"));
            }
        }
    }

    sealed class Replay : IFeedForwardAccelerator
    {
        public string Name => "CPU boundary replay";
        internal bool Fail, Corrupt, Cancel;
        internal int Uploads, Releases, Blocks, Calls;
        internal long Bytes, Microseconds, BlockMicroseconds;
        float[] hidden = [];

        internal void Reset()
        {
            Blocks = Calls = 0;
            Bytes = Microseconds = BlockMicroseconds = 0;
        }

        public IDeviceMatrix Upload(int outputs, int inputs, int group, ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales)
        {
            Uploads++;
            return new Matrix(this, new(outputs, inputs, group, codes, scales), inputs, outputs);
        }

        public void FeedForward(IDeviceMatrix inputProjection, IDeviceMatrix outputProjection, ReadOnlySpan<float> input,
            ReadOnlySpan<float> inputBias, ReadOnlySpan<float> outputBias, Span<float> result)
        {
            Blocks++;
            Bytes += (input.Length + result.Length) * sizeof(float);
            if (Cancel) throw new OperationCanceledException();
            if (Fail)
            {
                result[..(result.Length / 2)].Fill(float.NaN);
                throw new IOException("Injected failure after partial download.");
            }
            if (Corrupt) { result.Fill(float.NaN); return; }
            var first = (Matrix)inputProjection;
            int length = first.OutputSize(input.Length);
            if (hidden.Length < length) hidden = new float[length];
            long start = Stopwatch.GetTimestamp();
            var h = new Tensor(hidden, length);
            first.Run(input, inputBias, h.Span);
            ((Matrix)outputProjection).Run(Encoder.Swoosh(h).Span, outputBias, result);
            for (int i = 0; i < result.Length; i++) result[i] += input[i];
            long us = Stopwatch.GetElapsedTime(start).Ticks / 10;
            Microseconds += us;
            BlockMicroseconds += us;
        }

        sealed class Matrix(Replay parent, Int4Matrix matrix, int k, int n) : IDeviceMatrix
        {
            readonly Int4Workspace scratch = new(k, 64);
            internal int OutputSize(int length) => length / k * n;
            internal void Run(ReadOnlySpan<float> x, ReadOnlySpan<float> bias, Span<float> y) => matrix.Multiply(x, bias, y, scratch);
            public void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> bias, Span<float> output)
            {
                parent.Calls++;
                parent.Bytes += (input.Length + output.Length) * sizeof(float);
                long start = Stopwatch.GetTimestamp();
                Run(input, bias, output);
                parent.Microseconds += Stopwatch.GetElapsedTime(start).Ticks / 10;
            }

            public void Dispose()
            {
                parent.Releases++;
                matrix.Dispose();
                scratch.Dispose();
            }
        }
    }
}
