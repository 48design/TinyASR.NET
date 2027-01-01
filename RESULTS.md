# C# versus TinyASR INT4 on Linux x64

Measured on 2027-01-01. The speedup is Rust time divided by C# time for equal work. A value of 1.359× means 35.9% higher throughput and about 26.4% less elapsed time per call.

| Weights | Shapes | AVX-512 VNNI | AVX2 |
|---|---:|---:|---:|
| Original fr-de encoder | 8 | **1.359×** | **1.188×** |
| Synthetic, including irregular tails and groups of 32 and 128 | 12 | 1.291× | 1.131× |

## Original weights by input and output dimensions

M is the row count, N the output width, K the input width. All eight real weight matrices use groups of 64. Each result below is the geometric mean of the three run medians for that shape.

| M × N × K | AVX-512 VNNI | AVX2 |
|---|---:|---:|
| 1 × 512 × 512 | 1.626× | 1.269× |
| 4 × 1152 × 512 | 1.386× | 1.191× |
| 4 × 512 × 1152 | 1.323× | 1.250× |
| 8 × 384 × 1024 | 1.391× | 1.201× |
| 8 × 768 × 384 | 1.415× | 1.174× |
| 16 × 576 × 256 | 1.288× | 1.163× |
| 32 × 272 × 192 | 1.224× | 1.144× |
| 64 × 384 × 384 | 1.258× | 1.119× |

## Repeated runs

| Logical CPU | AVX-512 VNNI | AVX2 |
|---|---:|---:|
| 3 | [1.3623×](results/model-avx512-3.txt) | [1.1972×](results/model-avx2-3.txt) |
| 5 | [1.3722×](results/model-avx512-5.txt) | [1.1891×](results/model-avx2-5.txt) |
| 7 | [1.3427×](results/model-avx512-7.txt) | [1.1778×](results/model-avx2-7.txt) |

AMD EPYC 9V74, virtualized Debian 13 x64. .NET SDK 11.0.101, runtime 11.0.1, Release, tiered compilation disabled in the benchmark. Rust 1.101.0, LLVM 23.1.8, upstream Release profile and unchanged kernels at [caecfc07](https://github.com/dkaraush/tinyasr/blob/caecfc07cc1ebc5cc13337642ae7641c56455a6d/src/kernels.rs). Each run used one logical CPU for both processes, with no simultaneous benchmark runs.

The [raw CSVs](results) contain all 7,272 timing pairs. Each shape ran 101 alternating pairs targeting 2 ms per batch on the slower side. Each pair used equal repeat counts. No sample was removed. The median of Rust/C# ratios within each shape and run was taken first. The model aggregate is the geometric mean of those 24 medians, weighting each shape and run equally. Synthetic cases used one run on CPU 3 per ISA. Results include machine contention. Some interquartile ranges are wide, so small differences on individual layers should be interpreted cautiously.

## Scope and correctness

Each call includes activation quantization, grouped INT4 × INT8 matrix multiplication, rescaling, bias and output writes. The C# port reuses caller buffers. Rust uses the unmodified Linear::apply, Quant::gemm and native pool behavior, including scratch allocations. The speedup therefore includes the memory-management change. Weight packing, file I/O, process startup, correctness checks and warm-up are excluded. Both sides operate repeatedly on the same weights. Real model cases use the original weight codes and scales with synthetic, reproducible activations and biases. These figures do not predict end-to-end speech recognition time or accuracy.

- [920 C# products](results/tests.txt) checked against independent signed arithmetic across five dispatch options, plus [12 upstream tests](results/rust-tests.txt).
- [AVX-512](results/check-avx512.txt), [AVX2](results/check-avx2.txt), [256-bit VNNI](results/check-avxvnni.txt) and [scalar](results/check-scalar.txt) each matched 89,152 Rust output floats bit for bit in the extended synthetic checks. Only AVX-512 VNNI and AVX2 were timed against the corresponding Rust ISA.
- All 58,880 real-weight output values per run matched Rust bit for bit. No managed allocations were observed in measured C# calls. This counter covers managed allocations on the executing thread. Aligned weight storage and pooled scratch are acquired before measurement.

## Reproduction

See [benchmark setup](bench/README.md) for the model download, SHA-256 and build commands. Repeat the two model commands with CPU 3, 5 and 7. Use available CPU IDs on other machines. For the synthetic runs omit the model argument and use CPU 3.

```text
taskset -c 3 dotnet bench/bin/Release/net11.0/Bench.dll --rust bench/reference/target/release/tinyref --isa avx512 --model /tmp/fr-de.tzf.gz --ms 2 --pairs 101 --csv model-avx512-3.csv
DOTNET_EnableAVX512=0 taskset -c 3 dotnet bench/bin/Release/net11.0/Bench.dll --rust bench/reference/target/release/tinyref --isa avx2 --model /tmp/fr-de.tzf.gz --ms 2 --pairs 101 --csv model-avx2-3.csv
```
