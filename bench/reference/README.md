# Rust reference for TinyASR INT4

The [upstream directory](upstream) contains unmodified copies of `src/kernels.rs`, `src/par.rs`, `src/pool.rs`, `src/fbank.rs` and `LICENSE` from [dkaraush/tinyasr at caecfc07cc1ebc5cc13337642ae7641c56455a6d](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d). These sources are distributed under [Apache-2.0](upstream/LICENSE). File digests are recorded in [SHA256SUMS](SHA256SUMS). To verify on Linux, run `sha256sum -c SHA256SUMS` from this directory.

## Build and test

Run from the root of the benchmark project with stable Rust installed. Tested on Linux x86-64 with rustc 1.101.0, LLVM 23.1.8. The Cargo release profile matches upstream. There are no third-party Cargo packages or model downloads.

```text
cargo build --manifest-path bench/reference/Cargo.toml --release --locked --offline
cargo test --manifest-path bench/reference/Cargo.toml --release --locked --offline
```

The executable is `bench/reference/target/release/tinyref` on Linux and `bench/reference/target/release/tinyref.exe` on Windows. The benchmark host invokes it as a separate process.

## Measurement

The runner uses `Quant::new` once for weight packing, then passes `Weight::Int` and the bias to `Linear::apply`. The latter calls the original private `Quant::gemm`. Each timed call includes activation quantization, matrix multiplication, group scaling, bias, writing the output and returning the result to TinyASR's buffer pool. The timer excludes startup, I/O, packing and three warm-ups. The benchmark asserts a single execution thread. Rust's standard output buffer reuse policy applies, including its minimum of 4,096 elements. The original implementation allocates some temporary buffers per call.

On x86-64 the runner checks for the integer path and prints the actual dispatch on stderr. Leave `TINYASR_INT8`, `TINYASR_X86` and `TINYASR_INT_X86` unset for automatic selection. To force AVX2 on a compatible CPU, set both `TINYASR_X86=avx2` and `TINYASR_INT_X86=avx2`. This caps activation quantization as well as the matrix kernel.

## Standalone protocol

```text
tinyref input.bin output.bin repeats
```

All binary data is little-endian and row-major, with no padding. Input fields in order are four positive int32 dimensions `m, n, k, group`, then float32 activations `[m,k]`, signed byte weight codes `[n,k]` in -8…7, float32 scales `[n,k/group]` and float32 bias `[n]`. The group size must be divisible by 16 and must divide k. Output is the raw float32 matrix `[m,n]` from the last warm-up.

Positive repeats print one total elapsed time in nanoseconds. Zero starts persistent mode. After writing the output file, the runner prints `READY`. Each subsequent line on stdin requests a batch of the indicated size and yields one total elapsed time in nanoseconds on stdout. EOF exits.

## Log-mel reference

The separate feature fixture uses the unmodified upstream Fbank with deterministic 16 kHz PCM at five lengths. To regenerate tests/mel.bin on Linux from the repository root, run the following commands.

```text
rustc --edition 2024 --cfg 'feature="std"' -A dead_code -O bench/reference/features.rs -o /tmp/melref
/tmp/melref
```
