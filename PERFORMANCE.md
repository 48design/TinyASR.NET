# German speech performance

These paired measurements cover audio features, model inference, decoding and construction of the final string, including the streaming flush. They compare the [optimized C# implementation](https://github.com/48design/TinyASR.NET/commit/67a0d8903d9afa7b90bbe32a9801193188a90c83) with [upstream TinyASR](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d) on the same core. The first set used a single-assembly optimized Roslyn build of the CLI and library. The second used the solution's Release build. Both used .NET 11.0.1 with tiered compilation disabled and the same AVX-512 VNNI path. The second build also includes an AVX2 fallback. Rust used release settings. Neither model loading nor file reads are timed.

## Results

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

## Reproduce

Prepare the raw 16 kHz mono float files and build Rust using [the pinned instructions](SPEECH.md). Rebuild the reference helper with the current bench/compare.rs for its stdin mode. The comparison launches the Rust executable once. Run only a reference binary you built and trust. Both processes inherit the same CPU affinity on Linux. Each mode uses a single inference thread. Repeat the command with the second set of eight files and a round count of 3.

```text
dotnet build TinyASR.NET.slnx -c Release
taskset -c 6 dotnet cli/bin/Release/net11.0/Transcribe.dll fr-de.tzf --compare ./compare 8 de0.pcm de1.pcm de2.pcm de3.pcm
```

The second set used CPU 3. Round 0 warms both engines on the last clip. The starting engine alternates by round and clip. Each engine runs offline and then streaming using 1,600-sample packets. Both use greedy decoding with language index 1 and the same uncompressed fr-de TZF5 weights. Leave language and thread overrides unset. The command writes tab-separated results with text. The checked-in file drops transcripts and maps clip indices to MLS IDs.

## What changed

The C# encoder packs attention into small matrix tiles, vectorizes channel filters, and reuses positional projections when the left context stabilizes. INT8 projections process six input rows per weight load. The streaming front end retains the 13 overlapping feature frames. A bounded scratch cache retains up to 48 MiB of idle tensors per mode, in addition to the largest attention map and lazily computed token projections. Dispose the recognizer when finished. The recognizer still allocates. The zero-allocation tests apply to the isolated INT4 kernel.
