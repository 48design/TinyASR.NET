# Beam search

Use `TranscribeWords(pcm, beamWidth: 4)` for a short utterance or `StartLive` for repeated full-context decoding. Greedy streaming continues to use width 1. The default second-pass width is 4. A wider beam adds computation and scratch memory. A single recognizer runs one pass at a time.

## State reuse

Each recognizer owns a search workspace. A prefix is identified by its previous prefix and the new token ID. Paths with the same prefix can share decoder predictions even when they emit at different frames. A separate chain of emission records preserves token times. Merging adds log probabilities and keeps the first alignment. Stable partial selection preserves insertion order for equal scores.

The workspace compacts its state cache at frame boundaries once it reaches 128 entries. A duration jump can leave a hypothesis waiting in a future bucket. The compactor protects that hypothesis's state, or its parent if the new token is still pending. Recycled decoders restore the relevant LSTM or convolution history before advancing. Each new search clears its prefix IDs, history and scores while retaining the backing buffers. Storage can grow when a new beam width, phrase graph or utterance requires more space.

The joiner processes surviving hypotheses together. Four rows share each weight load on AVX-512 and AVX2/FMA. Normalization uses the allowed IDs in vocabulary order. This removes contributions of masked tokens whose probability is zero. Context scores are applied after normalization.

## Isolated German regression check

The input was the 10.65-second [German recording 4705_13109_000003](SPEECH.md) with the fr-de model. One offline encoding yielded 265 frames. The original C# beam search from [9c3cb9ad](https://github.com/48design/TinyASR.NET/commit/9c3cb9adb9db4f5fde51b0e164036e857509935f) and the optimized implementation ran on the same encoded frames using one process pinned to logical CPU 6 on a shared virtual AMD EPYC 9V74, .NET 11 Release, AVX-512. Both paths used the same loaded weights, one thread and beam width 4. The comparison included decoder construction, projections, search, timestamps and text assembly. Loading, feature extraction, encoding and the copy of the input were excluded.

After one warm-up per path, ten paired rounds alternated the starting implementation. Both emitted the same 46 token IDs at the same frames in every round. Managed bytes use GC.GetAllocatedBytesForCurrentThread. They measure allocation volume, excluding the retained workspace. Wall times varied under contention. These results cover the isolated C# decoder and cannot establish a full-session speedup over Rust.

| Round | Original ms | Optimized ms | Original bytes | Optimized bytes |
|---:|---:|---:|---:|---:|
| 1 | 206.31 | 111.68 | 2503312 | 10360 |
| 2 | 301.82 | 117.42 | 2505384 | 12432 |
| 3 | 292.95 | 478.16 | 2503312 | 10360 |
| 4 | 270.68 | 79.15 | 2505384 | 12432 |
| 5 | 100.16 | 55.70 | 2503312 | 10360 |
| 6 | 102.04 | 48.04 | 2505384 | 12432 |
| 7 | 97.74 | 49.70 | 2503312 | 10360 |
| 8 | 93.56 | 48.43 | 2505384 | 12432 |
| 9 | 99.31 | 48.00 | 2503904 | 10360 |
| 10 | 92.95 | 50.58 | 2505384 | 12432 |
| Median | 101.10 | 53.14 | 2,504,644 | 11,396 |

The [integration check](tests/BeamTests.cs) uses up to four seconds of the supplied German clip. It checks token and timestamp stability across beam widths, phrase biasing and reuse, then measures a warmed replay. The full-session benchmarks in the repository cover the additional cost of repeated decoding and live events.
