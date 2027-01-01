# German speech recognition comparison
> Historical single-pass measurement. See [the paired comparison with nine speakers](PERFORMANCE.md) for the optimized implementation.


## Scope

This is a small, single-speaker check of the German Zipformer path. It uses four human-read segments from [Multilingual LibriSpeech, German test split](https://huggingface.co/datasets/facebook/multilingual_librispeech/viewer/german/test), speaker 4705, chapter 13109. The source recording is [Wunderwelten, chapter 1](https://archive.org/details/wunderwelten_1911_librivox). The excerpts total 59.43 seconds and 112 reference words. Neither recordings nor model weights are bundled.

Both implementations used the pinned [fr-de TZF5 weights](bench/README.md), language index 1 and greedy decoding. Each recording was evaluated independently as a complete utterance and as 1,600-sample packets with a final flush. Streaming here measures the causal model without VAD or second-pass rescoring. The comparison uses the original Rust Model API at caecfc07, with visibility changed solely to expose the model module. No inference code in the Rust reference was replaced.

## Results

The following rows give edit counts against the dataset transcript. Lower is better. Lowercase both texts, extract runs matching [a-zäöüß]+ and compute word-level Levenshtein distances per clip. Divide the total by 112.

| MLS ID | Seconds | C# full | Rust full | C# live | Rust live |
|---|---:|---:|---:|---:|---:|
| 4705_13109_000000 | 17.97 | 5 | 5 | 7 | 7 |
| 4705_13109_000001 | 14.35 | 3 | 3 | 3 | 4 |
| 4705_13109_000002 | 16.46 | 4 | 3 | 6 | 6 |
| 4705_13109_000003 | 10.65 | 2 | 2 | 1 | 1 |
| Total | 59.43 | 14 | 13 | 17 | 18 |
| Word error rate | | 12.50% | 11.61% | 15.18% | 16.07% |

Six of eight final strings matched exactly. The offline result for clip 2 (zero-based) differed on “Weltals” versus “Weltalls”. On clip 1 in streaming mode, C# returned “Wirtschaft finden” and Rust returned “Weltschifffinden”. The reference says “Weltschiff finden”. Both versions made mistakes. The small WER difference does not establish a general accuracy advantage.

### Elapsed milliseconds

| ID suffix | C# full | Rust full | C# live | Rust live |
|---|---:|---:|---:|---:|
| 000000 | 3276 | 652 | 2365 | 1062 |
| 000001 | 3151 | 850 | 1639 | 1260 |
| 000002 | 2134 | 834 | 1735 | 542 |
| 000003 | 1397 | 220 | 1054 | 348 |
| Total | 9958 | 2556 | 6793 | 3212 |

Measured at [e8822522](https://github.com/48design/TinyASR.NET/commit/e8822522a558612cbd8450bc5220789bf5892f60), before adding word timestamps. One sequential pass per implementation on logical CPU 3 of a shared virtual AMD EPYC 9V74, .NET 11.0.1 and Rust 1.101.0, both Release. Model loading and input file reads were excluded. First-call JIT cost, session creation and finalization were included. Wall-clock times fluctuated heavily. Streaming times describe processing prerecorded data without sleeping, not the delay before text appears. The C# port still trails Rust end to end. The isolated [INT4 benchmark](RESULTS.md) covers only part of the workload.

Optimizations include prepacked VNNI projections, vectorized depthwise filters and a SIMD implementation of the upstream activation polynomials. Floating-point reduction order and platform-dependent approximations can change token decisions. The recognizer still allocates intermediate arrays. Allocation-free measurements apply only to the INT4 kernel.

## Reproduce

Use the first four rows of the German test split from [the Parquet export](https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/refs%2Fconvert%2Fparquet/german/test/0000.parquet). Save each audio byte array to a file. Convert each recording to little-endian 16 kHz mono float samples without normalization. For example, with FFmpeg installed:

```text
ffmpeg -i de0.opus -ar 16000 -ac 1 -f f32le de0.pcm
dotnet build TinyASR.NET.slnx -c Release
dotnet cli/bin/Release/net11.0/Transcribe.dll fr-de.tzf de0.pcm de1.pcm de2.pcm de3.pcm
dotnet tests/bin/Release/net11.0/Tests.dll fr-de.tzf.gz de3.pcm silero_vad.onnx
```

The optional integration test expects an audible utterance with intermediate text and at most 30 seconds. The CLI reports file, streaming flag, milliseconds and text. Set TINYASR_BEAM to a value from 1 to 16 to test full-context beam search. Set TINYASR_VAD to the decompressed Silero file to run the segmented mode instead.

For Rust, check out [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d) at that exact revision in a sibling folder named tinyasr. Change only `mod model;` to `pub mod model;` in its src/lib.rs. Use an uncompressed model file for the Rust runner.

```text
cargo build --manifest-path ../tinyasr/Cargo.toml --release --offline
rustc --edition 2024 -C panic=abort -O bench/compare.rs --extern tinyasr=../tinyasr/target/release/libtinyasr.rlib -o compare
./compare fr-de.tzf de0.pcm de1.pcm de2.pcm de3.pcm
```
