# INT4 benchmark

Run these commands from the project root using .NET SDK 11 and a recent stable Rust toolchain. The [reference runner](reference/README.md) contains the original Rust kernels. It runs in its own process. Rust is only needed to build that runner.

```text
cargo build --manifest-path bench/reference/Cargo.toml --release --locked --offline
dotnet build bench/Bench.csproj -c Release
dotnet bench/bin/Release/net11.0/Bench.dll --rust bench/reference/target/release/tinyref --verify
dotnet bench/bin/Release/net11.0/Bench.dll --rust bench/reference/target/release/tinyref --csv synthetic.csv
```

On Windows use `tinyref.exe`. To reduce scheduling noise, run both programs on one idle CPU. On Linux, prefix the last command with `taskset -c <cpu>` to pin the host and its child to the same logical processor.

## French and German model weights

The optional model fixture is the [compressed fr-de.tzf.gz from the pinned TinyASR revision](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/fr-de.tzf.gz). Download it to a temporary directory, keep it compressed and pass the file path to the benchmark. The fixture reader checks SHA-256 `bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226`.

```text
dotnet bench/bin/Release/net11.0/Bench.dll --rust bench/reference/target/release/tinyref --model /tmp/fr-de.tzf.gz --csv model.csv
```

For each of eight shapes the reader extracts the first matching unpadded 2D INT4 encoder tensor, decodes its weight codes and scales, and supplies those same arrays to both implementations. The CSV identifies that tensor. Batch sizes are illustrative. Activations and bias remain deterministic synthetic inputs. These timings cover linear layers only and do not measure speech recognition latency or word error rates.

## Options

| Option | Effect |
|---|---|
| `--verify` | Check bit equality and managed allocations, including halfway rounding and zero groups. The synthetic suite adds tail and unusual group sizes. Skip performance sampling. |
| `--case M,N,K,G` | Restrict to one shape. M is the number of input rows, N the output width, K the input width and G the quantization group size. G must be a multiple of 16 and divide K. With a model the tensor must exist. |
| `--isa auto` | Each implementation selects its own fastest supported path. The output shows both selections. |
| `--isa avx512` | Select the C# AVX-512 path and require Rust AVX-512 VNNI. |
| `--isa avx2` | Select the C# AVX2 kernel and force Rust AVX2 for quantization and multiplication. For a strict CPU cap also set `DOTNET_EnableAVX512=0` before starting .NET on an AVX-512 machine. |
| `--isa avxvnni` | Select 256-bit VNNI in C# and retain automatic Rust dispatch. Check the printed ISA before comparing speeds. |
| `--isa scalar` | Cross-check the C# scalar fallback against auto-selected Rust. |
| `--pairs 15 --ms 35` | Set the sample count and target milliseconds of the slower side per pair. |
| `--quick` | Use five pairs and eight milliseconds for exploration. |
| `--csv file.csv` | Save each paired sample. The nanosecond columns are total times for the batch of `repeats` calls. |

## Measurement

Both sides run single-threaded on the same input. Each measured call quantizes the activations, computes grouped dot products, rescales and adds bias, and writes all outputs. The C# side reuses its output and workspace. The Rust side uses the original TinyASR allocation and pooling policy. Times exclude process startup, matrix packing, model parsing, I/O, correctness checks and warm-up. The .NET project disables tiered compilation for consistent optimized code.

Each shape starts with three warm-up calls on each side. The host compares every finite output bit for bit, failing on any mismatch or non-finite value. It checks all outputs again after timing. It also fails on any managed allocation observed by `GC.GetAllocatedBytesForCurrentThread` around C# measurement loops. This counter does not measure native memory.

The host doubles the repeat count until the slower side takes at least three milliseconds and estimates the repeats needed for the requested duration. Every pair uses equal repeat counts, alternating the starting implementation. Times shown are median microseconds per call. The speedup is the median of paired Rust/C# elapsed-time ratios. Values above 1 favor C#. Brackets are the 25th and 75th percentiles of those ratios. The suite aggregate is the equally weighted geometric mean of the per-shape median ratios.
