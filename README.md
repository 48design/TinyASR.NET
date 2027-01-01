# TinyASR.NET

An independent C# port of [TinyASR by dkaraush](https://github.com/dkaraush/tinyasr), developed by [48design](https://github.com/48design) for local speech recognition on .NET 11.

**Early development.** Today you can run the INT4 linear layers and extract 80-bin log-mel features from 16 kHz audio. For full speech transcription, use [the upstream recognizer](https://github.com/dkaraush/tinyasr). The encoder, decoder and streaming recognition pipeline are still in development.

## Can C# keep up with the Rust kernels?

We compared identical inputs using eight sets of weights from TinyASR’s French/German encoder and synthetic activations. On one virtualized AMD EPYC 9V74, our single-threaded C# layer produced bit-identical outputs with **1.359× throughput on AVX-512 VNNI** and **1.188× on AVX2** relative to the original Rust layer. The measurements include differences in buffer reuse. They cover individual layers only.

[Inspect the raw data](results) · [Reproduce the benchmark](bench/README.md) · [Read the methodology](RESULTS.md)

## INT4 inference

C# implementation of TinyASR's single-threaded INT4 linear layer with INT8 activations. It computes grouped, dynamically quantized A × Wᵀ with optional bias. It uses only .NET APIs. Rust is used solely to build the separate benchmark reference.

The source is in [src](src). Open [TinyASR.NET.slnx](TinyASR.NET.slnx) or use the commands below. See [measurements](RESULTS.md), [benchmark instructions](bench/README.md) and [attribution](NOTICE.md).

## Build and validate

Run from the root with .NET SDK 11. No external NuGet packages are needed.

```text
dotnet build TinyASR.NET.slnx -c Release
dotnet tests/bin/Release/net11.0/Tests.dll
```

The test executable includes an independent signed scalar calculation. It exercises all supported dispatches, half-way rounding, extreme weights, zero groups, scalar tails, reuse, overlap guards, disposal and zero managed allocations after warm-up.

## Integration

Reference src/TinyAsr.Int4.csproj. Prepare one immutable matrix per layer, and keep one workspace per active stream and (K, group) pair. Reuse the same output buffer if its contents may be overwritten.

```csharp
using TinyAsr.Int4;

const int n = 16, k = 64, group = 64, m = 4;
var codes = new sbyte[n * k];
var scales = new float[n * (k / group)];
var input = new float[m * k];
var output = new float[m * n];
Array.Fill(codes, (sbyte)1);
Array.Fill(scales, 0.125f);
Array.Fill(input, 1f);

using var weights = new Int4Matrix(n, k, group, codes, scales);
using var workspace = new Int4Workspace(k, group);
weights.Multiply(input, [], output, workspace);
Console.WriteLine($"{weights.Kernel}  {output[0]}"); // 8
```

All buffers use row-major order. Pass signed weight codes in [-8, 7] as one sbyte per code at construction. The matrix packs them into two codes per byte and copies the scales. Original weight arrays can then be released. N, K and M are positive. Group size is a multiple of 16 up to 65,536 and divides K. Bias is empty or length N. Input and output lengths must be M × K and M × N. Output cannot overlap either input span. Use finite inference values with representable quantization scales. The API does not sanitize NaNs or infinities. Dispose matrices and workspaces after use.

## Implementation

- Automatic selection prefers AVX-512 VNNI, then 256-bit VNNI, AVX2 and scalar. Pass a Kernel value to force a supported path.
- NativeMemory.AlignedAlloc reserves 64-byte-aligned weight storage owned by a SafeHandle. The workspace rents a single ArrayPool<int> buffer for 32 activation rows, scales and offset corrections.
- Packing adds the unsigned zero point once and maps four consecutive K values to each output lane. The two-panel AVX-512 path reuses each activation broadcast across 32 outputs.
- The AVX2 path corrects two int16 sub-sums independently for groups up to 64. Each corrected lane is bounded by 32 × 8 × 127 = 32,512. Larger groups widen partial sums every 32 inputs. Vector128 operations reduce maxima and pack quantized values.
- The layer retains the original group rescaling and floating-point addition order. The caller supplies output spans. There are no per-call buffer rentals or native allocations in Multiply.
- This is a standalone kernel package. A complete ASR engine would still require feature extraction, encoder orchestration, decoding, streaming, language handling and model loading. The fixture reader is restricted to the pinned French/German model. Dedicated ARM and WebAssembly SIMD kernels and the separate high-precision activation path are outside this x64 benchmark.

## Credits

The recognition architecture, model format and reference implementation come from [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr). This independent project is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE.md) for the exact upstream revision and changes.

## Audio features

Reference audio/TinyAsr.Audio.csproj. Supply mono PCM floats at 16 kHz. FrameCount with complete set to false returns only frames with enough input for the entire window. At the end of the recording use the default to include the reflected boundary.

```csharp
using TinyAsr.Audio;

var mel = new LogMel();
var pcm = new float[16000];
Span<float> features = stackalloc float[LogMel.Bins];
for (int i = 0; i < LogMel.FrameCount(pcm.Length); i++)
{
    mel.Frame(pcm, i, features);
    // Consume this frame before reusing the buffer.
}
```
