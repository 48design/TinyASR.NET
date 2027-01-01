# Model startup and prepacked weights

The default `Recognizer` reads a TZF or gzipped TZF directly. It packs INT4 weights straight from the checkpoint nibbles, reuses a temporary byte buffer across layers and expands half-precision scales in place. No cache directory is created.

For applications that restart frequently with compressed weights, use a persistent directory owned by the application.

```csharp
using TinyAsr;

string directory = Path.Combine(
    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
    "MyApplication", "TinyASR");
using var recognizer = Recognizer.OpenCached("fr-de.tzf.gz", directory, language: "de");
Console.WriteLine(recognizer.LoadedFromCache);
```

Thread selection is independent of the stored CPU weights.

```csharp
using var tuned = Recognizer.OpenCached("fr-de.tzf.gz", directory, "de",
    new HardwareOptions { AutoTune = true, MaxThreads = 4 });
```

A configured accelerator bypasses the disk cache because its upload interface requires the original quantized codes. The cache currently supports little-endian CPU hosts. Reuse an open recognizer for sequential utterances to avoid repeated file access and setup.

## Cache lifecycle

- The source file remains required. Each open hashes its exact bytes with SHA-256. A changed source, a different packing version or a different CPU layout gets a separate entry. An identical file copied to another path can reuse the entry.
- On a miss, the loader reads the source, then writes a temporary file beside the destination and atomically renames it. This first open does extra work. Cache read or write failures such as insufficient permissions fall back to ordinary model loading.
- On a hit, the loader checks the cache checksum, format, layout and source digest. It loads INT4 matrices directly into aligned native storage and restores the prepared INT8, float panel and regular float tensors. Each recognizer owns its weight buffers. Decoder state, audio and transcripts are never written to the cache.
- Load only trusted checkpoints and keep cache directories private. Checksums detect corruption. Anyone with write access could substitute data and compute another checksum. Treat cache files as copies of the model with the same distribution and access restrictions.
- Entries remain on disk until removed. Delete old `tinyasr-v*.pack` entries to recover space. For the tested fr-de file, the cache used 53,087,405 bytes on AVX-512. The gzipped source used 32,274,593 bytes.

## Timing a load

Run a Release build in a fresh process for each configuration. Use the same model for all runs. To measure cache hits, create the cache once before running. The following example accepts a model path and an optional cache directory.

```csharp
using System.Diagnostics;
using TinyAsr;

for (int i = 0; i < 6; i++)
{
    long before = GC.GetAllocatedBytesForCurrentThread();
    long start = Stopwatch.GetTimestamp();
    using (var model = args.Length > 1
        ? Recognizer.OpenCached(args[0], args[1])
        : new Recognizer(args[0]))
    {
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        long bytes = GC.GetAllocatedBytesForCurrentThread() - before;
        Console.WriteLine($"{i}\t{model.LoadedFromCache}\t{ms:F2}\t{bytes}");
    }
    GC.Collect();
    GC.WaitForPendingFinalizers();
}
```

## French/German checkpoint results

These are constructor timings for [the fr-de checkpoint](SPEECH.md) on logical CPU 8 of a shared virtual AMD EPYC 9V74, .NET 11.0.1 Release with tiered compilation disabled. A private build isolated the loader and packing changes. The baseline uses [9c3cb9ad](https://github.com/48design/TinyASR.NET/commit/9c3cb9adb9db4f5fde51b0e164036e857509935f). Each row used a separate process, one excluded warm-up and five measurements. File data was on the local temporary filesystem. Results include file open, model parsing or cache validation, and initialization. They exclude the first cache write, recognition, disposal and garbage collection between measurements.

| Source | Loading method | Five measured times in ms | Median | Median managed MB |
|---|---|---|---:|---:|
| TZF | Previous | 291.78, 443.19, 253.92, 441.29, 485.92 | 441.29 ms | 132.00 |
| TZF | Direct | 198.53, 150.95, 139.82, 144.46, 188.84 | 150.95 ms | 50.09 |
| TZF | Cache hit | 191.64, 143.61, 112.20, 106.22, 123.08 | 123.08 ms | 23.34 |
| TZF.gz | Previous | 739.24, 650.26, 585.35, 994.12, 686.65 | 686.65 ms | 132.00 |
| TZF.gz | Direct | 278.19, 480.15, 355.27, 249.35, 222.60 | 278.19 ms | 50.10 |
| TZF.gz | Cache hit | 104.02, 115.61, 88.67, 91.04, 92.89 | 92.89 ms | 23.34 |

Managed MB means bytes allocated by the calling thread divided by one million. Native buffers and peak working set are excluded. Results vary with CPU and filesystem load. For uncompressed models the two file scans required by cache validation can outweigh the cost of packing directly, as seen in earlier trials. Compare both options on the deployment hardware.

The integration test compares the first open and cache hit on word text, timestamps and streaming output. It truncates a temporary cache to test automatic recovery and alters a copy of the source while preserving its length and timestamp to verify invalidation. A separate local check compared cached and directly prepared outputs on three seconds of German speech using all five [tested bundles](README.md#compatibility).
