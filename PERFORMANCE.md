# German speech performance

## Six paired rounds on 12 recordings

The optimized C# path processed the same 187.55 seconds of human-read German audio as the [Rust reference](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d) in each round. Nine speakers contributed 416 reference words. Both engines used the same fr-de TZF5 file, one inference thread, greedy decoding, 100 ms streaming packets and a final flush. Timings cover feature extraction, inference, decoding and construction of the final string. Model loading, file access and a warm-up are excluded.

| Mode | C# total | Rust total | C# throughput vs Rust | C# median round | Rust median round | C# wins |
|---|---:|---:|---:|---:|---:|---:|
| Offline | 33.770 s | 39.200 s | **1.161×** | 5.530 s | 6.428 s | 5 of 6 |
| Streaming | 45.863 s | 49.822 s | **1.086×** | 7.348 s | 8.206 s | 5 of 6 |

[All timings and managed allocations](results/pooled-speech.tsv) include the excluded round 0. Relative throughput equals Rust time divided by C# time. The median of the six paired throughput ratios was 1.074× offline and 1.115× streaming. Error counts were unchanged from the [accuracy check](#accuracy). These measurements apply to the low-level greedy APIs. Streaming measures processing prerecorded audio as fast as possible. Microphone latency, voice activity detection, beam search and adaptive live re-decoding require separate measurements.

The machine was a shared virtual AMD EPYC 9V74 with AVX-512 VNNI. Both processes ran on logical CPU 3, using .NET 11.0.1 Release with tiered compilation disabled and Rust 1.101.0 Release. Other workloads were active and the wall times varied substantially. For example, offline round totals ranged from 4.784 to 6.946 s in C# and from 5.604 to 8.252 s in Rust. This is evidence of competitive speed on this host. A guaranteed lead on other hardware or recordings cannot be inferred.

### Why change buffer reuse?

[Before pooling across lengths](results/prepool-speech.tsv), the [expanded port](https://github.com/48design/TinyASR.NET/commit/3c46dae99c974f4fdb0e508ae3d085ec225b7479) trailed Rust offline on the eight additional recordings, taking 17.141 s versus 12.512 s over three rounds. The original four files ran six rounds. Different lengths frequently invalidated the exact-size scratch cache. Zipformer now keeps logical shapes separate from capacity, so offline projections can reuse storage across utterances. Wide SIMD handles attention exponentials and convolution gates. Eight-lane softmax accumulation preserves the prior summation order.

Median managed allocation per offline call fell from 34.65 MB to 1.34 MB across the two runs. The sets had different repetition counts. Allocations are bytes on the calling thread, measured with GC.GetAllocatedBytesForCurrentThread. They exclude unmanaged storage and describe allocation volume, not peak memory. Streaming still allocated a median 5.74 MB per clip. The complete recognizer allocates. The zero-allocation checks cover the isolated INT4 kernel.

### Reproduce this run

Follow [the input and reference build instructions](SPEECH.md). Use the MLS IDs in the TSV, in order, naming the first four files de0.pcm through de3.pcm and the remaining eight hold0.pcm through hold7.pcm. Both engines use language index 1. The first engine alternates by clip and round. The comparison invokes the local reference executable. Use a binary you built and trust.

```text
dotnet build TinyASR.NET.slnx -c Release
taskset -c 3 dotnet cli/bin/Release/net11.0/Transcribe.dll fr-de.tzf --compare ./compare 6 de0.pcm de1.pcm de2.pcm de3.pcm hold0.pcm hold1.pcm hold2.pcm hold3.pcm hold4.pcm hold5.pcm hold6.pcm hold7.pcm
```

### Check elapsed times and German WER locally

Add `> paired.tsv` to the comparison command to save raw results. Supply a UTF-8 text file with one German reference transcript per recording in command-line order. The report validates all pairs, checks for transcript changes between rounds, excludes the warm-up and counts edit distances once per clip. Keep the raw output private if the speech is sensitive. The checked-in timing files omit transcripts and support a timing-only report.

```text
dotnet cli/bin/Release/net11.0/Transcribe.dll --report paired.tsv references.txt
dotnet cli/bin/Release/net11.0/Transcribe.dll --report results/pooled-speech.tsv
```

### Check the public session APIs

The second harness runs Silero VAD, the recording iterator and the live session with adaptive re-decoding and beam width 4. It uses the public Rust APIs. Pass uncompressed weights to Rust. The output columns are path, mode, number of partial events and final text.

```text
rustc --edition 2024 -C panic=abort -O bench/sessions.rs --extern tinyasr=../tinyasr/target/release/libtinyasr.rlib -o sessions
./sessions fr-de.tzf silero_vad.onnx de3.pcm de1.pcm
dotnet cli/bin/Release/net11.0/Transcribe.dll fr-de.tzf --sessions silero_vad.onnx de3.pcm de1.pcm
```

On these two samples both implementations produced partial and committed text. For clip 1 both final strings matched their Rust counterparts. For clip 3 the two implementations differed on individual words in both modes. Actual processing times influence when the live session revises text, so event counts can differ. See also the [long recording test](RECORDINGS.md#verification).

## AVX2 fallback

This separate check uses the four original clips from speaker 4705 (59.43 seconds, 112 words) on logical CPU 4 of the same host. Both runtimes were limited to AVX2 and FMA. The Rust executable receives TINYASR_X86 through the parent process. The C# tests confirmed that AVX-512 and AVX-VNNI were unavailable with this setting on this host. These are software feature limits on a virtual machine with AVX-512, so a physical AVX2-only processor may behave differently.

| C# build and raw measurements | Rounds | C# / Rust offline time | Relative throughput | C# / Rust streaming time | Relative throughput |
|---|---:|---:|---:|---:|---:|
| [Packed float projections](results/avx2-before.tsv) | 3 | 14.864 / 11.307 s | 0.761× | 14.437 / 10.776 s | 0.746× |
| [Add packed INT8](results/avx2-int8.tsv) | 3 | 7.773 / 9.215 s | 1.186× | 7.935 / 9.510 s | 1.198× |
| [Add 4-row attention](results/avx2-attention.tsv) | 5 | 16.149 / 14.066 s | 0.871× | 15.799 / 14.828 s | 0.939× |
| [Add channel filters](results/avx2-filters.tsv) | 6 | 15.059 / 17.525 s | 1.164× | 15.594 / 17.255 s | 1.107× |

The final build won four of six offline rounds and five of six streaming rounds. Its median round took 2.318 s offline and 2.527 s streaming, compared with 2.695 s and 2.895 s in Rust. Each engine returned the same transcripts throughout these four experiments. Offline word errors were 14 for C# and 13 for Rust out of 112 reference words. Streaming errors were 17 for C# and 18 for Rust.

Each row starts a fresh comparison. Changes in host load affected both engines, so the differences between rows cannot be attributed solely to the corresponding code change. The optimized INT8 kernel broadcasts four activation bytes at a time and reuses a panel of eight weights across four input rows. The attention kernel uses four rows to keep both halves of each result in registers. Channel filters share input and filter address calculations across four vectors.

```text
DOTNET_EnableAVX512=0 TINYASR_X86=avx2 taskset -c 4 dotnet cli/bin/Release/net11.0/Transcribe.dll fr-de.tzf --compare ./compare 6 de0.pcm de1.pcm de2.pcm de3.pcm
```

## Earlier optimization run

These paired measurements cover audio features, model inference, decoding and construction of the final string, including the streaming flush. They compare the [optimized C# implementation](https://github.com/48design/TinyASR.NET/commit/67a0d8903d9afa7b90bbe32a9801193188a90c83) with [upstream TinyASR](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d) on the same core. The first set used a single-assembly optimized Roslyn build of the CLI and library. The second used the solution's Release build. Both used .NET 11.0.1 with tiered compilation disabled and the same AVX-512 VNNI path. The second build also includes an AVX2 fallback. Rust used release settings. Neither model loading nor file reads are timed.

### Earlier results

A round processes each recording once per engine and mode. Aggregate throughput divides total audio duration by total elapsed time across all measured rounds. For equal amounts of audio the relative throughput is Rust elapsed time divided by C# elapsed time. The median columns show the median of the individual round totals, to expose sensitivity to scheduling.

| Recordings | Rounds | Mode | C# total | Rust total | Relative throughput | C# median | Rust median |
|---|---:|---|---:|---:|---:|---:|---:|
| Original 4 | 8 | Offline | 22.707 s | 24.168 s | 1.064× | 3.091 s | 2.806 s |
| Original 4 | 8 | Streaming | 26.161 s | 27.530 s | 1.052× | 3.190 s | 3.334 s |
| Additional 8 | 3 | Offline | 17.557 s | 19.331 s | 1.101× | 6.779 s | 7.034 s |
| Additional 8 | 3 | Streaming | 19.288 s | 26.788 s | 1.389× | 4.963 s | 8.107 s |

The results are consistent with competitive throughput on this host. They do **not** establish a reliable speed advantage. This virtual AMD EPYC 9V74 was shared and heavily contended. On the first set, for example, C# offline round totals ranged from 1.631 to 4.182 s and Rust from 1.925 to 4.796 s. The median favored Rust offline on this set. Streaming measures processing time without sleeping between packets. It does not measure microphone-to-text latency.

[All elapsed times and C# managed allocations](results/speech.tsv) include the warm-up rows marked 0. Those rows are excluded from the table. Use [the earlier single-pass experiment](SPEECH.md) for historical context only. It included first-call compilation and was recorded under a different host load.

## Accuracy

The original four MLS German test clips contain 112 reference words from speaker 4705. The second set takes the first clip of each of the next eight distinct speakers in the same [Parquet file](https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/refs%2Fconvert%2Fparquet/german/test/0000.parquet), in file order. It adds 304 reference words and 128.12 seconds. The TSV records every source ID. Error counts use [the same normalization](SPEECH.md) and count each clip once, regardless of the number of repetitions.

| Mode | C# original + additional | Rust original + additional | C# WER | Rust WER |
|---|---:|---:|---:|---:|
| Offline | 14 + 29 | 13 + 30 | 10.34% | 10.34% |
| Streaming | 17 + 43 | 18 + 43 | 14.42% | 14.66% |

All repeats of each engine produced the same text. Eighteen of the 24 final strings were identical across engines. A single word of difference does not establish a quality advantage. The recordings are human-read books. Conversational speech, background noise and other languages require separate evaluation.

### Reproduce the earlier run

Prepare the raw 16 kHz mono float files and build Rust using [the pinned instructions](SPEECH.md). Rebuild the reference helper with the current bench/compare.rs for its stdin mode. The comparison launches the Rust executable once. Run only a reference binary you built and trust. Both processes inherit the same CPU affinity on Linux. Each mode uses a single inference thread. Repeat the command with the second set of eight files and a round count of 3.

```text
dotnet build TinyASR.NET.slnx -c Release
taskset -c 6 dotnet cli/bin/Release/net11.0/Transcribe.dll fr-de.tzf --compare ./compare 8 de0.pcm de1.pcm de2.pcm de3.pcm
```

The second set used CPU 3. Round 0 warms both engines on the last clip. The starting engine alternates by round and clip. Each engine runs offline and then streaming using 1,600-sample packets. Both use greedy decoding with language index 1 and the same uncompressed fr-de TZF5 weights. Leave language and thread overrides unset. The command writes tab-separated results with text. The checked-in file drops transcripts and maps clip indices to MLS IDs.

### Earlier optimizations

The C# encoder packs attention into small matrix tiles, vectorizes channel filters, and reuses positional projections when the left context stabilizes. INT8 projections process six input rows per weight load. The streaming front end retains the 13 overlapping feature frames. A bounded scratch cache retains up to 48 MiB of idle tensors per mode (the current implementation also has a 24 MiB embedding cache), in addition to the largest attention map and lazily computed token projections. Dispose the recognizer when finished. The recognizer still allocates. The zero-allocation tests apply to the isolated INT4 kernel.
