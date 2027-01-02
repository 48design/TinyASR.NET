# TinyASR.NET Windows benchmark

[48DESIGN GmbH](https://www.48design.de/) · [TinyASR.NET](https://github.com/48design/TinyASR.NET) · [Rust reference](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d)

## Run with a double-click

1. Extract **TinyASR-Benchmark-win-x64.zip** on 64-bit Windows 10 or 11. Keep the `reference` folder next to the executable. Close other compute-intensive programs.
2. Double-click **Benchmark-AB.cmd** for the full comparison. The first run downloads about 78 MiB from GitHub and Hugging Face. The executable includes .NET 11. No SDK, Git, Rust, FFmpeg or Python installation is needed.
3. Watch progress in the German console. Press Ctrl+C to cancel. A local HTML report opens when all suites finish. Use the links at the top to switch between live and offline results.
4. For a separate diagnostic run, double-click **Benchmark-Profile.cmd**. Profiling adds synchronization and can affect automatic device selection. Use the first run for performance comparisons.

| Launcher | Workload | Measured rounds |
|---|---|---:|
| `TinyASR.Benchmark.exe` | Live Rust, CPU, CUDA blocks and managed Fast modes | 1 |
| `Benchmark-AB.cmd` | Offline 1 thread, offline 4 threads, live, all device policies | 3 |
| `Benchmark-Profile.cmd` | Same suites with extra CUDA timing and matrix shape data | 1 |
| `Benchmark-Packed.cmd` | Full comparison with experimental warp quantization and DP4A | 3 |

Each suite checks 3,621 projection and 5,760 feed-forward output values on the selected GPU before warm-up. A failed check disables CUDA for that suite and records an error. For each completed `--ab` invocation the program also writes a ZIP next to the timestamped directory. The ZIP includes all reports, hardware details, references and transcripts. It stays local until you choose to share it.

The ZIP is unsigned. Use a copy from a trusted source. Windows may display a publisher warning. GPU testing needs a supported NVIDIA GPU and a working CUDA driver. The app prefers a device named 4090, then tries CUDA device 0. CPU and Rust tests also run without CUDA.

The bundled cross-build uses **Windows GNU** for Rust. For direct comparison with a prior **Windows MSVC** run, rebuild the reference with the matching Rust toolchain as described below. Keep the same driver, power profile and background load across runs.

## What is compared

The benchmark uses 187.55 seconds of human-read [German Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) audio, twelve recordings, nine speakers and 416 reference words. Concentus decodes Opus to mono float32 16 kHz PCM. Every engine receives identical samples. The samples can differ slightly from the earlier FFmpeg decode used for the [Linux measurements](https://github.com/48design/TinyASR.NET/blob/main/LIVE_PERFORMANCE.md). The ZIP contains no weights or speech recordings.

| Engine | Execution policy |
|---|---|
| Rust | Unmodified upstream library, optimized release build |
| C# CPU | Managed CPU reference |
| C# CUDA Proj | Individual INT4 projections, minimum 16,777,216 multiply-accumulates |
| C# CUDA | Same threshold, eligible pairs run as device-resident feed-forward blocks |
| C# Auto | Eligible projections or blocks, minimum 67,108,864 multiply-accumulates, speed check enabled |

**Proj and CUDA use the same build** to isolate the effect of keeping intermediates on the device. Both disable the speed check and retain numerical verification. Proj and Auto are included with `--ab`. Each CUDA policy has its own recognizer. The live and Fast variants of a given policy share weights and calibration. Reports omit failed GPU variants and give the reason. A valid Auto run may use the CPU throughout. Check the accelerated clip and block counts before attributing a speedup to CUDA.

All modes use fr-de.tzf, Silero VAD and beam width 4. Each engine warms up on the last clip, then execution order rotates by clip and round. Download, model loading, file I/O and warm-up are excluded. There are no sleeps between packets.

- **Live** runs on one CPU thread with 100 ms packets, a 320 ms minimum correction interval and full finalization. Timers include VAD, greedy streaming, full-context corrections, event handling and Finish. Session construction and final text joining are excluded. Pauses and processing speed can affect the actual correction schedule.
- **Fast** is a separate managed live profile with a 3.2 s correction interval and FastFinish. This can change the last words. Compare Fast rows against C# CPU Fast. Rust always uses its upstream live defaults.
- **Offline** feeds 1 s packets to the recording APIs with either one or four CPU threads. Both timers include recording construction, VAD, decoding, finalization and assembling the text.

## Reports and cache

Each run has a timestamped directory under `%LOCALAPPDATA%\48DESIGN\TinyASR.Benchmark\reports`. A full comparison puts live results at the top level and completed recordings in `Offline-1` and `Offline-4`. The app never uploads reports or accesses the microphone.

- `Benchmark.html` compares average seconds per round, throughput, median, nearest-rank p95 and worst clip latencies. A ratio above 1× indicates higher throughput than the named baseline. Push p95 is the median of per-clip 95th percentiles. Expand recordings to inspect changed transcripts.
- `Benchmark.json` includes hardware, build, Rust executable and PCM SHA-256 hashes, every transcript, individual timings, device selection decisions, rejected modes, model load and CUDA initialization times, and warm-up measurements. `Seconds` is the total over all measured rounds. `SecondsPerRound` is the arithmetic mean of `RoundSeconds`.
- `Measurements.tsv` contains per-clip measurements. It is updated after each completed clip. Managed allocations cover the calling thread. Offline rows use zero for inapplicable live metrics.
- `Shapes.tsv` is produced with `--profile`. It groups quantization and multiplication time by engine, operation, row count and matrix dimensions.

WER divides total word edits by total reference words across all measured rounds, ignoring punctuation and case. `ChangedTranscripts` counts exact text differences from the corresponding CPU variant. `WordEditsFromCpu` counts normalized word edits against that variant.

`CudaProjections` counts accepted results, including two projections per accepted block. Device counters also include work done during verification and calibration. Upload and download counts and bytes cover activations. `PeakResidentBytes` includes backend buffers across all loaded models sharing the accelerator, excluding the CUDA context and driver memory.

During profiling, stream markers time quantization and multiplication. Host timers measure transfers, explicit waits and the overall accelerator path. These intervals overlap. Their sum cannot be used as end-to-end latency. Device timing fields are zero outside profiling, except for initialization. Use a separate Nsight run to inspect GPU occupancy and memory bandwidth.

The sibling `cache` directory holds fr-de.tzf, silero_vad.onnx, a SHA-256-verified prefix of the pinned Parquet file, the decoded PCM files and reference text. The program verifies source bytes and regenerates PCM on launch. A valid cache works offline. Deleting the cache causes a new download.

## Optional commands

Run these commands from the extracted directory in PowerShell.

```powershell
.\TinyASR.Benchmark.exe --ab --live --gpu-index 0 --rounds 3
.\TinyASR.Benchmark.exe --ab --offline 4 --profile --rounds 1
.\TinyASR.Benchmark.exe --ab --offline 1 --packed --quick --rounds 1
.\TinyASR.Benchmark.exe --no-open --no-pause --cpu-only
```

`--packed` opts into experimental warp quantization and packed multiplication for all CUDA variants. Compare runs with and without this flag separately. `--quick` uses the first four recordings. Use 1–20 rounds. `--cache DIR` and `--output DIR` relocate the files. Use `--rust EXE` only with a trusted, protocol-compatible local reference. It overrides the bundled executable and its build-time hash check. Older live-only reference executables cannot measure offline recognition.

## Rebuild the ZIP from source

From the repository root on Windows with .NET 11 SDK, Git, Rust for x64 MSVC and the C++ linker installed, run the following command.

```powershell
.\windows\Publish.ps1
```

The script verifies upstream revision caecfc07cc1ebc5cc13337642ae7641c56455a6d, builds the original Rust library with a wrapper around its live and recording APIs, and publishes `artifacts\TinyASR-Benchmark-win-x64.zip`. Supply a compatible prebuilt harness with `-ReferenceBinary`. The managed CPU package remains independent of Rust, CUDA and the benchmark dependencies.
