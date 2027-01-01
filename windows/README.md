# TinyASR.NET Windows benchmark

[48DESIGN GmbH](https://www.48design.de/) · [TinyASR.NET](https://github.com/48design/TinyASR.NET) · [Rust reference](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d)

## Run with a double-click

1. Extract **TinyASR-Benchmark-win-x64.zip** to a local folder on 64-bit Windows 10 or 11. Keep the reference subfolder next to the executable.
2. Double-click **TinyASR.Benchmark.exe**. The first run downloads about 78 MiB from GitHub and Hugging Face. The executable includes .NET 11. No SDK, Git, Rust toolchain, FFmpeg or Python installation is needed.
3. Close other compute-intensive programs. Wait for the warm-up and all measured clips. The German console shows each engine and recording. Press Ctrl+C to cancel. A local HTML report opens in the default browser after a successful run.

The archive is unsigned. Use a copy from a trusted source. Windows may display a publisher warning. GPU testing needs a supported NVIDIA GPU and a working CUDA driver. The app prefers a device named 4090, then tries CUDA device 0. No compatible device is required for the CPU and Rust tests.

## Reports and cache

Each run has a timestamped directory under `%LOCALAPPDATA%\48DESIGN\TinyASR.Benchmark\reports`. The app writes `Benchmark.html`, `Benchmark.json` and `Measurements.tsv`. JSON includes hardware, the Rust executable hash, per-clip PCM hashes, recognized text and reference text. The TSV contains numbers and recording IDs. A partially completed run can leave a TSV with finished clips. The app never uploads reports or accesses the microphone.

The sibling `cache` directory holds fr-de.tzf, silero_vad.onnx, a compressed dataset fragment, the twelve decoded PCM files and reference text. On each launch, the program verifies the source bytes and regenerates the PCM files. A valid cache works offline. Deleting the cache causes a new download.

## What is compared

The benchmark uses 187.55 seconds of human-read [German Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) audio, nine speakers and 416 reference words. It decodes the Opus samples in managed code with Concentus. These samples can differ slightly from the earlier FFmpeg decode used for the [Linux measurements](https://github.com/48design/TinyASR.NET/blob/main/LIVE_PERFORMANCE.md). All engines in one run receive the same mono float32 16 kHz PCM. Only a SHA-256-verified prefix of the pinned Parquet file is needed. The archive contains no weights or speech recordings.

| Variant | Recognition path | Minimum correction interval | Finalization |
|---|---|---:|---|
| Rust | Original upstream Session on one CPU thread | 320 ms | Full |
| C# CPU | .NET 11 on one CPU thread | 320 ms | Full |
| C# CUDA | Same C# path with CUDA INT4 projections | 320 ms | Full |
| C# CPU Fast | .NET 11 on one CPU thread | 3.2 s | FastFinish |
| C# CUDA Fast | Same fast path with CUDA INT4 projections | 3.2 s | FastFinish |

Use the first three rows to compare engines. The Fast profiles change the correction schedule and can alter the last words. The Rust session always uses its upstream defaults. Both implementations adjust their schedules based on elapsed time and pauses. The CUDA path uses ILGPU for eligible INT4 layers with at least 16,777,216 multiply-accumulates. All other work stays on the CPU. Numerical verification runs before accepting projections. The benchmark disables the normal per-layer speed gate to measure the cost of offloading, including transfers. A GPU is not guaranteed to be faster. If CUDA fails validation or no verified GPU work occurs, the report omits the CUDA scores and displays the reason.

Each engine warms up on the last clip before measurement. Execution order rotates by clip and round. Timers cover Silero VAD, greedy streaming, full-context sentence corrections with beam width 4, event consumption and Finish. Model and session creation, download, I/O, joining the final text and report generation are excluded. There is no sleep between 100 ms packets. Latency measurements exclude audio capture and any UI queue. WER is the sum of word edit distances divided by the sum of reference word counts, ignoring punctuation and case. A ratio above 1.0 means higher throughput than Rust. Push P95 is the median of per-clip 95th percentiles. Managed allocations cover the calling thread during inference.

## Optional commands

Run these commands from the extracted directory in PowerShell.

```powershell
.\TinyASR.Benchmark.exe --quick
.\TinyASR.Benchmark.exe --gpu-index 0 --rounds 3
.\TinyASR.Benchmark.exe --no-open --no-pause --cpu-only
```

Quick mode measures the first four recordings. Use 1–20 rounds (default 1). The optional `--cache DIR` and `--output DIR` arguments relocate the files. Use `--rust EXE` only with a trusted, protocol-compatible local reference. It overrides the bundled executable and its build-time hash check. For reproducible comparisons, keep the same hardware, power profile, driver and background load across runs.

## Rebuild the ZIP from source

From the repository root on Windows with .NET 11 SDK, Git, Rust for x64 MSVC and the C++ linker installed, run the following command.

```powershell
.\windows\Publish.ps1
```

The script verifies upstream revision caecfc07cc1ebc5cc13337642ae7641c56455a6d, builds the original Rust library with the public live API harness, and publishes the app to `artifacts\TinyASR-Benchmark-win-x64.zip`. An existing build of the harness can be supplied using `-ReferenceBinary`. The distributed cross-build uses the Windows GNU target. This changes the linker and executable digest. The core library and its NuGet package remain independent of Rust and all benchmark-only dependencies.
