# CUDA feed-forward experiment

**Recommendation. Keep CPU as the default and hold the CUDA NuGet release.** The original RTX 4090 results show a slowdown on every workload relative to the same C# CPU configuration. The new implementation removes two activation transfers per eligible pair. The end-to-end benefit on an NVIDIA device remains unmeasured.

[Run the Windows comparison](windows/README.md) · [Hardware API](HARDWARE.md) · [Local packages](PACKAGING.md) · [Linux measurements](results/gpu)

## Original hardware measurements

The supplied Windows benchmark archive covers [managed revision 022a8c8](https://github.com/48design/TinyASR.NET/tree/022a8c8847b135966db3e89bd169b016fc2908b7) and the [unmodified Rust library caecfc0](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d). The host used an i7-5930K (AVX2), RTX 4090, driver 621.47, Windows x64 build 26200, .NET 11.0.1, ILGPU 1.5.3 and Rust 1.100.1 MSVC. The 12 German Multilingual LibriSpeech clips contain 187.55 seconds of speech from nine speakers and 416 reference words. The 180 live rows passed SHA-256 comparison against the locally decoded float32 mono 16 kHz PCM. All suites used fr-de.tzf, Silero VAD and beam width four.

Time is the mean of three corpus passes after warm-up with rotating execution order. Clip latencies are median, nearest-rank p95 and maximum over 36 whole recordings, including finalization. They measure processing time for varying clip lengths. WER aggregates edits over 1,248 words. The four-thread results use the dedicated four-thread run.

| Mode | Engine | Seconds | Audio × | WER | Median / p95 / max per clip (ms) |
|---|---|---:|---:|---:|---:|
| Live | Rust | 103.02 | 1.82 | 11.54% | 9282 / 11069 / 11085 |
| Live | C# CPU | 87.87 | 2.13 | 11.38% | 7833 / 9226 / 9250 |
| Live | C# CUDA | 92.66 | 2.02 | 11.46% | 8269 / 9452 / 9838 |
| Live Fast | C# CPU | 27.71 | 6.77 | 10.34% | 2296 / 3358 / 4248 |
| Live Fast | C# CUDA | 33.05 | 5.67 | 10.34% | 2672 / 4461 / 6085 |
| Offline 1 | Rust | 15.58 | 12.04 | 10.82% | 1405 / 1767 / 1794 |
| Offline 1 | C# CPU | 8.44 | 22.23 | 10.10% | 736 / 921 / 926 |
| Offline 1 | C# CUDA forced | 9.56 | 19.63 | 10.58% | 803 / 1054 / 1055 |
| Offline 1 | C# CUDA auto | 8.86 | 21.17 | 10.10% | 764 / 1002 / 1625 |
| Offline 4 | Rust | 6.09 | 30.79 | 10.82% | 559 / 646 / 651 |
| Offline 4 | C# CPU | 6.94 | 27.04 | 10.10% | 618 / 724 / 733 |
| Offline 4 | C# CUDA forced | 9.92 | 18.91 | 10.58% | 847 / 1079 / 1108 |
| Offline 4 | C# CUDA auto | 7.24 | 25.91 | 10.10% | 632 / 793 / 813 |

Matched live uses one thread, 100 ms input packets, 320 ms between corrections at minimum and full finalization. Median finish times were 841.34 ms Rust, 289.64 ms CPU and 323.78 ms CUDA. Managed Fast uses 3.2 s and FastFinish. Offline uses the recording API. Forced CUDA requires 16 Mi multiply-accumulates per projection, automatic requires 64 Mi and a measured speedup.

The baseline confirms 113,149 accepted live CUDA projections and 27,288 Fast projections, hence at least 280,874 explicit activation transfers. The time gaps to CPU were 4.79 s and 5.34 s per pass respectively. Fast had fewer calls but a larger penalty. Call count alone cannot identify the limiting stage. The original memory sampler recorded 374.15 MiB peak across 1,224 samples including the driver context. The original device and simulator checks both passed 3,621 values. No CUDA errors were reported.

## What changes at the device boundary

The two projections, both biases, SwooshL and residual addition now form one optional operation. The implementation retains the residual and hidden tensor in VRAM. It still launches four kernels per block. The quantization buffers are reused on one stream. Other eligible projections use the same revised kernels in both comparison modes. Automatic selection compares medians of warm synchronized calls for each shape and row range. See [selection and recovery](HARDWARE.md#selection-and-recovery).

A CPU-backed implementation of the actual device interfaces counted host activation spans at the forced threshold. It ran the full recognizer and checked the complete offline text after each clip. Counts include verification calls within the measured interval and exclude weights, biases and warm-up. They describe the requested data volume. There is no PCIe timing in this test.

| Replay | Projections | Blocks | Uploads + downloads | Activation bytes |
|---|---:|---:|---:|---:|
| Offline, individual | 2,205 | 0 | 4,410 | 2,514,536,576 |
| Offline, blocks | 2,205 | 540 | 3,330 | 1,417,611,392 |
| Live, individual | 53,506 | 0 | 107,012 | 31,617,762,048 |
| Live, blocks | 52,969 | 17,532 | 70,874 | 15,183,872,640 |
| Fast, individual | 9,787 | 0 | 19,574 | 7,190,926,208 |
| Fast, blocks | 9,600 | 2,910 | 13,380 | 3,656,332,544 |

Offline saved **1,096,925,184 bytes (43.62%)** and **1,080 calls (24.49%)** per corpus, with identical text for all 12 recordings. CPU time spent inside the emulated eligible operations was 1.413 s of 5.810 s in that block replay, including 0.965 s inside the paired blocks. The remaining 4.397 s was outside these calls. This split is specific to the Linux replay. The input, output and weight buffers were host memory. Order, cache state and host load affect these times.

Live scheduling depends on measured decode time. Actual correction counts and transcripts can change even on CPU. Three live clips differed from the CPU host trace for each of the two device-interface replays. Fast had zero differences for individual projections and one for blocks. The two live rows per mode above therefore cover slightly different work.

To separate scheduling from arithmetic, a second correctness test fixed the live scheduler's existing `DecodeRtf` input at 0.25 for all three variants. This changes the work selected by the scheduler. The test reports counts only and supplies **no speed measurements**. All 12 full transcripts matched the host for both interface implementations in each mode. The same number of projections ran in each pair.

| Controlled replay | Projections | Blocks | Individual bytes | Block bytes | Reduction |
|---|---:|---:|---:|---:|---:|
| Live | 8,763 | 2,640 | 6,706,339,968 | 3,536,821,376 | 47.26% |
| Fast | 5,859 | 1,830 | 4,054,245,504 | 2,082,368,640 | 48.64% |

Run the following from the root with a benchmark cache containing exactly the twelve PCM files, model and VAD. The first three commands use real clocks. The last two test text parity with deterministic scheduling. Each test warms on the longest clip.

```powershell
$cache = Join-Path $env:LOCALAPPDATA '48DESIGN\TinyASR.Benchmark\cache'
dotnet run -c Release --project tests -- --trace-blocks $cache
dotnet run -c Release --project tests -- --trace-blocks $cache live
dotnet run -c Release --project tests -- --trace-blocks $cache fast
dotnet run -c Release --project tests -- --check-blocks $cache live
dotnet run -c Release --project tests -- --check-blocks $cache fast
```

## CPU regressions and Rust comparison

An AMD EPYC 9V74 Linux x64 host with AVX-512, .NET 11.0.1 and Rust 1.100.1 replayed the same PCM files. These are CPU measurements on a shared machine. Each line below comes from one measured pass after warm-up, with one CPU pinned for live or offline 1 and four for offline 4. The live comparison used the same original driver and replaced only the recognition assembly between runs. The combined offline driver uses the same upstream revision. The Linux and Windows times cannot be combined into speedup ratios.

| Mode | Engine | Seconds | WER | Median / p95 / max per clip (ms) |
|---|---|---:|---:|---:|
| Live before | Rust | 91.09 | 11.06% | 7917 / 11331 / 11331 |
| Live before | C# CPU | 73.66 | 11.54% | 6343 / 8337 / 8337 |
| Fast before | C# CPU | 21.02 | 10.34% | 1776 / 2670 / 2670 |
| Live after | Rust | 90.04 | 11.78% | 7585 / 10301 / 10301 |
| Live after | C# CPU | 75.79 | 10.82% | 6821 / 8459 / 8459 |
| Fast after | C# CPU | 21.83 | 9.86% | 1738 / 3272 / 3272 |
| Offline 1 after | Rust | 13.75 | 10.10% | 1262 / 1740 / 1740 |
| Offline 1 after | C# CPU | 7.54 | 10.10% | 642 / 919 / 919 |
| Offline 4 after | Rust | 9.17 | 10.10% | 695 / 1292 / 1292 |
| Offline 4 after | C# CPU | 8.10 | 10.10% | 640 / 1003 / 1003 |

The live CPU passes took 2.9% and 3.8% longer after the change. The unchanged Rust engine also returned different word error counts across its two runs. A single adaptive pass cannot resolve a small regression. Offline CPU and Rust produced equal WER but three differing transcripts in each thread configuration.

A [paired CPU-only check](results/gpu/paired-offline.tsv) loaded both assemblies in separate load contexts, warmed the last clip, pinned one CPU and alternated which version ran first per recording and round. Four full offline passes took 28.061 s before and 27.500 s after. All 48 paired transcripts matched exactly. The before/after median latency was 596.41/575.57 ms, p95 was 839.95/795.69 ms and maximum was 911.21/836.12 ms. These timings include decoding and collection of the text. Calling-thread allocations over all four passes were 312,337,984/312,345,936 bytes. The sample supports offline parity. It does not establish a general CPU speed improvement.

## Why projection tolerance cannot guarantee transcript parity

### Windows RTX 4090 archive

The original forced CUDA runs changed three of the twelve offline transcripts in every round with either thread count. Two additional edits explain the change from 42/416 to 44/416 (10.10% to 10.58% WER).

| Clip | CPU | Forced CUDA | Change in edits |
| --- | --- | --- | ---: |
| 4705_13109_000003 | los | lose | 0 |
| 1844_1599_000000 | Kleiderdecken und | Kleiderdeckenden | +1 |
| 3588_1614_000000 | Abgrundes | Abgründes | +1 |

Automatic CUDA matched the CPU's 10.10% WER with one thread, yet **13 of 36 complete transcripts differed**. In each round, “Weltalsalf” became “Weltalls auf” on 4705_13109_000002 (−2 edits), offsetting the two additional edits above. In round one only, “sauberen” became “sauber” on 4705_13109_000000 (zero net change). With four threads, all 36 automatic CUDA transcripts matched the CPU exactly.

### CPU arithmetic experiment

The original multiply kernel compiled offline for SM 8.9 with ILGPU 1.5.3 and ptxas 12.8 used an FFMA for the INT4 group accumulator. Fused multiply-add rounds the combined operation once. The AVX2 implementation rounds the product before addition. This is a plausible mechanism for differences. The offline compilation cannot establish the exact instructions the Windows driver produced.

The following experiment emulated that choice on CPU. It measured numerical effects only. All other recognition code ran unmodified at managed revision 022a8c8847b135966db3e89bd169b016fc2908b7. The test used .NET 11.0.1 on Linux x64, AMD EPYC 9V74, AVX2 and FMA, one thread, beam width 4, fr-de.tzf, Silero and 12 SHA-256 verified PCM files. Each mode warmed on the final clip before processing the entire corpus once. A custom IInt4Accelerator used the original forced threshold of 16 × 1024² MACs. Every clip's dispatch count matched the archived CUDA run. The recognizer retained the CPU result of each first-use verification, as in the original implementation.

| Arithmetic | Edits / 416 | WER | Exact transcript matches vs local CPU |
| --- | ---: | ---: | ---: |
| CPU | 42 | 10.10% | 12 / 12 |
| Control, separate multiply and add | 42 | 10.10% | 12 / 12 |
| Fused group accumulation | 41 | 9.86% | 10 / 12 |
| Fused activation rounding only | 42 | 10.10% | 12 / 12 |
| Both fused | 41 | 9.86% | 10 / 12 |

The Linux CPU matched all twelve normalized Windows CPU transcripts and eleven raw transcripts. The one punctuation difference was a comma after “edler”. Fusing group accumulation reproduced the “Kleiderdeckenden” substitution in the forced CUDA archive and the “Weltalls auf” substitution in the automatic archive. It did not reproduce “lose” or “Abgründes”. The direction of aggregate WER depends on which substitutions occur.

The control run also compared each projection with a fused variant on the **same input**. Only separate multiply/add results were passed downstream in this comparison. The following counts exclude warm-up and first-use verification.

| Comparison | Fused group accumulation | Fused activation rounding |
| --- | ---: | ---: |
| Projections with at least one changed value | 2,205 / 2,205 | 0 / 2,205 |
| Changed output values | 120,679,170 / 341,798,432 (35.31%) | 0 |
| Maximum absolute difference | 3.0517578 × 10⁻⁵ | 0 |
| Maximum absolute difference divided by (1 + absolute reference) | 4.2202582 × 10⁻⁶ | 0 |
| Violations of the existing scaled 10⁻⁵ tolerance | 0 | 0 |

All projection checks passed despite changes to two transcripts in the end-to-end runs. Retain the tolerance and compare complete transcripts on the target RTX 4090. A paired run with explicit separate products and the same model, PCM, thresholds and thread limits is needed to determine how much of the original WER change remains.

To reproduce the arithmetic variants in an isolated baseline build, disable AVX-512 and AVX-VNNI. In the alternate backend's copy of the AVX2 INT4 kernel, replace the four group additions in `Narrow` with `Fma.MultiplyAdd(dotAsFloat, weightScale * activationScale, accumulator)`. Test activation rounding independently by fusing the input times inverse scale with the signed half before truncation. Preserve the integer dot products and the baseline scales. Keep first-use verification and collect both the side-by-side output deltas on identical inputs and the transcripts in separate downstream runs.

### Static code-generation check

The kernels were compiled offline on Linux x64 with .NET 11 Release, ILGPU 1.5.3 and the NVIDIA CUDA 12.8 toolchain (ptxas 12.8.93, nvdisasm 12.8.90). The PTX compiler was configured for SM 8.9, ISA 8.0. ILGPU emitted PTX version 8.0, target sm_80. We assembled for Ada sm_89. These are static observations. Actual SASS may differ after the NVIDIA driver's own JIT. Neither occupancy nor throughput is known from offline assembly.

| Kernel | Registers/thread | Stack bytes | Spill stores/loads (bytes) | Observation |
|---|---:|---:|---:|---|
| 022a8c8 Quantize | 40 | 0 | 0/0 | Scalar quantization |
| 022a8c8 Multiply | 40 | 0 | 0/0 | Group accumulation contracted to FFMA |
| Quantize | 20 | 0 | 0/0 | Explicitly rounded scaling, one inverse per group |
| Multiply | 40 | 0 | 0/0 | FMUL, FMUL, FADD at group accumulation |
| QuantizeWarp | 21 | 0 | 0/0 | Three SHFL sites, one inside the maximum reduction loop |
| MultiplyPacked | 40 | 0 | 0/0 | Sixteen IDP.4A.S8.S8 sites per unrolled 64-weight group, rounded accumulation |

The static SASS body of the 64-element group loop, from .L_x_1 to the backward branch inclusive, has 454 instructions for the old projection, 401 for the revised scalar projection and 128 for the packed projection. This excludes the epilogue. Static instruction count does not predict speed.

To reproduce with a temporary .NET 11 console app, reference the GPU project, enable implicit usings and copy the following Program.cs. Run with the first two kernel names and omit the explicit O2 for the old revision. The application uses the ILGPU PTX backend without a CUDA device.

```csharp
using ILGPU;
using ILGPU.Backends;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.PTX;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using TinyAsr.Gpu;
using System.Reflection;
using var c = Context.Create(builder => builder.Default().Optimize(OptimizationLevel.O2));
using var b = new PTXBackend(c, CudaArchitecture.SM_89, CudaInstructionSet.ISA_80, null!);
foreach (string name in args)
{
    var m = typeof(IlgpuAccelerator).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!;
    var ep = name == "QuantizeWarp"
        ? EntryPointDescription.FromExplicitlyGroupedKernel(m)
        : EntryPointDescription.FromImplicitlyGroupedKernel(m);
    var ptx = (PTXCompiledKernel)b.Compile(ep, default(KernelSpecialization));
    File.WriteAllText(name + ".ptx", ptx.PTXAssembly);
}
```

```sh
dotnet run -c Release -- Multiply Quantize MultiplyPacked QuantizeWarp
for k in Multiply Quantize MultiplyPacked QuantizeWarp; do
  ptxas -arch=sm_89 -v -o "$k.cubin" "$k.ptx"
  nvdisasm "$k.cubin" > "$k.sass"
done
```

Examine the instructions surrounding group accumulation and packing. Division helpers may use FFMA unrelated to the dot products. The simulator tests the warp logic and scalar integer equivalent. Native dp4a execution and CUDA arithmetic still need hardware verification.

## Physical validation and release criteria

1. Run **Benchmark-AB.cmd** without a profiler on the original machine. Use one warm-up and three measured rounds with the same model, PCM hashes, beam, finalization and intervals. Compare the revised projection path against the block path in the same binary. Use the archive above to compare against the original implementation. The cross-compiled bundle uses Rust Windows GNU. Rebuild with the [MSVC script](windows/README.md#rebuild-the-zip-from-source) for the original compiler target.
2. Run **Benchmark-Profile.cmd** separately for activation transfer bytes and host times, quantization and projection event times, launches, waits, device-buffer allocations, peak bytes, and per-shape frequencies. Compare whole clip time against time inside the accelerator to identify host work. Host waits overlap kernel events. A/B mode loads three separate sets of weights on one device. Use a single policy to assess memory for one recognizer. The context and driver are outside the device-buffer counter.
3. For an independent timeline, capture the executable in Nsight Systems with CUDA tracing. Use `--ab --offline 4 --quick --rounds 1 --no-open --no-pause` for a short diagnostic run. Inspect copy calls, enqueue gaps and synchronization. Use Nsight Compute on a representative high-cost shape to measure achieved occupancy, memory throughput, register pressure and stalls. Compare against **Benchmark-Packed.cmd** with the warp and DP4A path enabled. Inspect device SASS before attributing changes to an instruction. None of these hardware metrics was available on the Linux host.
4. Check `CudaError`, `Rejected`, device work counts, initialization and first-use timings. Compare individual transcripts, WER, median, p95 and worst-case latency. Automatic runs can use the CPU throughout. A failure or zero accepted work provides no evidence of a CUDA speedup.
5. The initial goals are under 87.87 s matched live, 27.71 s Fast and 6.09 s offline at four threads with over 30.79× throughput, without a quality regression. Stretch goals are 60 s, 20 s and 4 s with over 46.89× offline throughput. No new hardware times are claimed. Require repeatable gains over a fresh CPU control before releasing the add-on.

Keep attention and convolution on the existing path until a device trace identifies a profitable next boundary. Investigate tiled projections if matrix time dominates or larger resident regions if transfers and waits dominate. The current backend exposes only complete synchronous operations to callers. It provides no general device tensor API or Tensor Core path.
