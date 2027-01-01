# German live transcription benchmarks

These measurements use [TinyASR.NET 7990f03](https://github.com/48design/TinyASR.NET/commit/7990f035d527d2396bf42414e080266824551413) and the [original Rust implementation](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d). The test feeds recorded human speech through the public live session APIs. Each engine runs Silero voice detection, the streaming recognizer, adaptive full-context corrections with a beam width of four, sentence handling, partial events and finalization. TinyPar is disabled. The fr-de checkpoint has no turn head.

For dictation with immediate stop, start with the following setting. It kept the standard C# correction cadence, reduced median finalization below 100 ms and produced two more word errors than the C# default across 416 words. Leave FastFinish disabled if a final full-context pass matters more than response time.

```csharp
var live = recognizer.StartLive("silero_vad.onnx", new LiveOptions { FastFinish = true });
```

## Results

The [12 German MLS recordings](results/live-inputs.tsv) contain 187.55 seconds of read speech, 416 reference words and nine speakers. Each line below is one paired sweep of the same files. Relative throughput equals Rust time divided by C# time. Finish is the median of 12 calls, one at the end of each original recording. No silence was appended to the benchmark inputs.

| C# session settings | C# time | Rust time | Throughput | C# / Rust word errors | C# / Rust Finish |
|---|---:|---:|---:|---:|---:|
| [Default](results/live-default.tsv) | 43.487 s | 109.999 s | 2.529× | 39 / 45 | 556 / 1,012 ms |
| [320 ms corrections](results/live-320ms.tsv) | 90.029 s | 106.831 s | 1.187× | 46 / 48 | 343 / 741 ms |
| [FastFinish](results/live-fast.tsv) | 33.935 s | 111.736 s | 3.293× | 41 / 47 | 19.8 / 1,069 ms |
| [320 ms and FastFinish](results/live-320ms-fast.tsv) | 79.011 s | 96.780 s | 1.225× | 50 / 48 | 22.5 / 693.6 ms |

**Correction cadence accounts for much of the speed difference.** C# defaults to 3.2 seconds between full-context corrections during continuous speech. Rust uses 320 ms. Both can correct earlier on pauses and emit greedy partials between corrections. Both adapt the schedule to elapsed processing time, so even the 320 ms comparison can trigger different amounts of work. In the first pair C# produced 254 nonempty partials and Rust produced 281. In the second pair the counts were 345 and 310. The 1.187× result is below the 1.20× target with upstream cadence and full finalization.

**Latency and accuracy.** The default reached 9.38% WER against 10.82% in Rust. At 320 ms the rates were 11.06% and 11.54%. Errors are the sum of per-clip word edit distances after lowercasing and extracting German letter sequences. The default C# median of per-clip 95th percentile Push durations was 61.41 ms, versus 344.89 ms in Rust. A single C# correction can still exceed the 100 ms packet interval. Run capture separately from inference. The test did not simulate sound card, queue or UI latency.

**Stopping during speech.** With `FastFinish = true` and the default cadence, the final words can come from the causal stream. This yielded 9.86% WER against 11.30% in its Rust pair. All 12 Finish calls in that sweep completed within 75.4 ms. A [separate C# check](results/live-fast-check.tsv) had a 21.87 ms median, one 262.16 ms outlier and 43 word errors. The 100 ms goal therefore holds for the median in this mode, with no worst-case guarantee. The default retains full-context finalization. Use [the session options](LIVE.md) to choose between them. The largest Push in the default sweep took 1.96 seconds, and the largest in the fast sweep took 1.05 seconds. Both include blocking sentence corrections. Fast finalization does not solve capture backpressure.

With both the upstream interval and fast finalization enabled, C# reached 12.02% WER versus 11.54% for Rust. All 12 C# Finish calls took less than 100 ms. This profile cleared the throughput target but made two more word errors than Rust. The longest took 87.33 ms. Choose the correction interval and finalization policy separately. A one-word difference here moves WER by about 0.24 percentage points.

**Memory.** Tracked managed allocations during Push, event collection and Finish fell from [3,353,135,192 bytes](results/live-before.tsv) on [9c3cb9a](https://github.com/48design/TinyASR.NET/commit/9c3cb9adb9db4f5fde51b0e164036e857509935f) to 45,725,552 with the new defaults (−98.64%) and 143,710,920 at 320 ms (−95.71%). The baseline used two runs of seven and five recordings after an interrupted process, with a warm-up for each group. Its total was 95.311 seconds with 45 word errors. Treat it as a separate allocation baseline. These figures are cumulative allocations on the calling thread. They exclude native buffers and construction of the recognizer, session, Silero instance and timer array. The optimized session reserves about 7.5 MiB for PCM and feature storage before measurement. Event arrays and strings still allocate.

## Continuous session

The [one-hour replay](results/live-soak.tsv) passed 57,600,000 samples through one default session and called Finish once. It repeated clip 3 (10.65 seconds) with 2.2 seconds of zeros between repetitions, truncating the last cycle to exactly 60 minutes. The test counted 6,164 committed words and 4,494 partial events including clears. It discarded the events after counting them.

Each audio minute the test sampled managed live bytes after a forced collection, process working set and cumulative managed allocation. Managed live memory grew from 72.31 MB after minute 1 to 84.63 MB after minute 60. Across the last 20 minutes it stayed between 84.63 and 84.87 MB, with a working set of 156.49 to 160.38 MB. The run took 631.87 seconds of wall time on CPU 1. This checks retention under a repeated speech and silence workload with periodic collections and a 192 MiB GC heap limit. A real-time hour of varied microphone input without forced GC remains a different test.

## Runtime selection

Two fresh processes per configuration ran the first four recordings, 59.43 seconds in total per run. Each process warmed up on clip 3. All eight sweeps had 16 errors in 112 words. The [runtime data](results/live-runtime.tsv) includes per-clip results. JIT, PGO and portable NativeAOT ran in forward and reverse order on CPU 6. The AVX2-specific build ran separately on CPU 5.

| LiveBench configuration | First sweep | Second sweep |
|---|---:|---:|
| Release JIT, tiered compilation disabled | 9.79 s | 12.72 s |
| Tiered JIT, dynamic PGO enabled | 14.11 s | 18.28 s |
| Portable NativeAOT | 92.82 s | 106.05 s |
| NativeAOT with AVX2 and speed optimization | 19.71 s | 16.86 s |

LiveBench disables tiering by default. To reproduce the PGO check, use a copy of the Release output with both `System.Runtime.TieredCompilation` and `System.Runtime.TieredPGO` true in LiveBench.runtimeconfig.json. The library leaves all runtime settings to its host. The TSV labels these configurations jit, pgo, aot and avxldr, in table order. The short PGO test includes ongoing tiering. Portable NativeAOT made substantially fewer partial updates as the adaptive scheduler reduced work. A separate `IlcInstructionSet=native` experiment stalled before the first measurement and was stopped. For this host, prefer the non-tiered JIT. AVX2-specific executables require a compatible CPU.

```bash
dotnet publish livebench -c Release -r linux-x64 -p:PublishAot=true -p:CppCompilerAndLinker=gcc -o out/portable
dotnet publish livebench -c Release -r linux-x64 -p:PublishAot=true -p:CppCompilerAndLinker=gcc -p:IlcInstructionSet=avx2 -p:OptimizationPreference=Speed -o out/avx2
```

## Reproduce

Use the [German input preparation steps](SPEECH.md) and [recording order](results/live-inputs.tsv). Name clips 0–3 de0.pcm through de3.pcm and clips 4–11 hold0.pcm through hold7.pcm. Each file contains raw mono little-endian float32 PCM at 16 kHz. Put the matching transcripts in references.txt, one line per file. Use the same uncompressed fr-de.tzf and silero_vad.onnx models in both processes. Build the upstream library at caecfc07cc1ebc5cc13337642ae7641c56455a6d. The reference build used for these tests also exposed the model module for an earlier benchmark. The live harness only needs public APIs and uses the original inference code.

```bash
cargo build --manifest-path ../tinyasr/Cargo.toml --release --offline
rustc --edition 2024 -O -C panic=abort bench/live.rs --extern tinyasr=../tinyasr/target/release/libtinyasr.rlib -o live-rust
dotnet build TinyASR.NET.slnx -c Release
export DOTNET_GCHeapHardLimit=C000000 DOTNET_GCConserveMemory=7
taskset -c 4 dotnet livebench/bin/Release/net11.0/LiveBench.dll fr-de.tzf silero_vad.onnx ./live-rust 1 de?.pcm hold?.pcm > paired.tsv
dotnet cli/bin/Release/net11.0/Transcribe.dll --report paired.tsv references.txt
dotnet cli/bin/Release/net11.0/Transcribe.dll --report results/live-default.tsv
dotnet livebench/bin/Release/net11.0/LiveBench.dll --soak fr-de.tzf silero_vad.onnx de3.pcm 60
```

Insert `--refresh-ms=320`, `--fast-finish` or both before the model path to select another C# policy. The Rust session always uses upstream defaults. Replace the executable argument with `-` for C# only. The number after the executable is the measured round count. Include the last file as a warm-up in round zero, which the report excludes. Raw output contains private transcripts. The published TSVs omit transcripts and warm-ups. Each row includes timing in microseconds, the number of nonempty partials and the word edit count.

The benchmark used .NET 11.0.1 and Rust 1.101.0 on a shared Linux AMD EPYC 9V74 VM with AVX-512 VNNI. Each pair alternated order by clip on the same logical CPU, one inference thread per process. Other jobs, including the memory test, ran on separate logical CPUs. Host contention was substantial. Wall-clock time covers 1,600-sample packets replayed without sleeping, event collection and finalization. It excludes file reads, model and session construction, cross-process communication and joining the final text. Each process loads its model once. The result is a small workload sample, with no claim about conversational German, other CPUs or physical GPUs.
