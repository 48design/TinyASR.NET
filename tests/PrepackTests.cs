using TinyAsr;

internal static class PrepackTests
{
    internal static void Run(string modelPath, float[] pcm)
    {
        var temp = Directory.CreateTempSubdirectory("tinyasr-prepack-");
        try
        {
            string file = Path.Combine(temp.FullName, Path.GetFileName(modelPath));
            File.Copy(modelPath, file);
            var clip = pcm.AsSpan(0, Math.Min(pcm.Length, 48_000));
            Word[] baseline;
            string streamed;
            using (var cold = Recognizer.OpenCached(file, temp.FullName))
            {
                if (cold.LoadedFromCache) throw new Exception("Unexpected initial cache hit.");
                baseline = cold.TranscribeWords(clip);
                var stream = cold.StartStream();
                stream.Push(clip);
                streamed = stream.Finish();
            }
            using (var hit = Recognizer.OpenCached(file, temp.FullName))
            {
                if (!hit.LoadedFromCache || !hit.TranscribeWords(clip).SequenceEqual(baseline))
                    throw new Exception("Prepacked inference mismatch.");
                var stream = hit.StartStream();
                stream.Push(clip);
                if (stream.Finish() != streamed) throw new Exception("Prepacked streaming mismatch.");
            }

            var packed = Directory.GetFiles(temp.FullName, "*.pack").Single();
            using (var cache = File.OpenWrite(packed)) cache.SetLength(128);
            using (var recovered = Recognizer.OpenCached(file, temp.FullName))
                if (recovered.LoadedFromCache || !recovered.TranscribeWords(clip).SequenceEqual(baseline))
                    throw new Exception("Invalid cache recovery.");
            using (var restored = Recognizer.OpenCached(file, temp.FullName, "de", new HardwareOptions { AutoTune = false }))
                if (!restored.LoadedFromCache) throw new Exception("Cache was not rebuilt.");

            // Keep the length and timestamp identical. A changed model must invalidate the cache.
            var time = File.GetLastWriteTimeUtc(file);
            using (var source = File.OpenWrite(file)) source.WriteByte(0);
            File.SetLastWriteTimeUtc(file, time);
            try
            {
                using var stale = Recognizer.OpenCached(file, temp.FullName);
                throw new Exception("Changed model accepted from stale cache.");
            }
            catch (Exception ex) when (ex is InvalidDataException or NotSupportedException or EndOfStreamException) { }
            Console.WriteLine("Prepacked model parity, corruption recovery and source invalidation passed.");
        }
        finally { temp.Delete(true); }
    }
}
