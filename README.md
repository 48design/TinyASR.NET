# TinyASR.NET

An independent C# port of [TinyASR by dkaraush](https://github.com/dkaraush/tinyasr), developed by [48design](https://github.com/48design) for local speech recognition on .NET 11.

**Preview for the French/German TZF5 model.** Transcribe short recordings, receive text while speaking or run a second pass after a pause. The recognizer, Zipformer encoder, LSTM/TDT decoder and optional Silero VAD run in C# without a Rust library, ONNX Runtime or cloud service.

[German speech comparison](SPEECH.md) · [Supported features and remaining differences](#compatibility) · [Kernel results](RESULTS.md)

## Recognize German speech

Use [the tested fr-de.tzf.gz](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/fr-de.tzf.gz). Keep the file compressed or decompress it to fr-de.tzf. Reference `recognition/TinyAsr.csproj` and provide 16 kHz mono floating-point PCM in the range −1 to 1. Load trusted model files only. Reuse a recognizer sequentially and use separate instances for concurrent processing.

```csharp
using TinyAsr;

static string Recognize(string modelPath, IEnumerable<float[]> microphoneBlocks)
{
    using var model = new Recognizer(modelPath, "de");
    var session = model.StartStream();
    string previous = "";
    foreach (var samples in microphoneBlocks)
    {
        session.Push(samples);
        string current = session.Text;
        if (current != previous) Console.WriteLine(current);
        previous = current;
    }
    return session.Finish();
}
```

The live encoder consumes 77 feature frames initially and advances by 64 frames (640 ms). It preserves the convolution, attention and decoder states across calls. Input blocks may be any length. `Text` contains the cumulative greedy output. Call `Finish()` once the microphone stops to flush delayed frames.

For a short utterance up to 30 seconds, call `model.Transcribe(pcm)` for greedy decoding or `model.Transcribe(pcm, beamWidth: 4)` for TDT beam search. Full-context attention grows quadratically with duration.

For approximate word timestamps in greedy mode, call `model.TranscribeWords(pcm)` offline or `session.GetWords()` during streaming and after `Finish()`. Each snapshot contains text, start and end times relative to the first sample. The algorithm groups SentencePiece tokens, shifts their 40 ms frame positions back by 320 ms and joins gaps of up to 120 ms. It clips times to the input duration and does not trim silence using VAD. The last word can change as new tokens arrive.

### Speech detection and second pass

Download and decompress [silero_vad.onnx.gz](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/silero_vad.onnx.gz). Use the same model instance as above.

```csharp
var conversation = new Conversation(model, "silero_vad.onnx");
foreach (float[] block in microphoneBlocks)
{
    foreach (var segment in conversation.Push(block))
        Console.WriteLine(segment);
    Console.WriteLine(conversation.Partial);
}
foreach (var segment in conversation.Finish()) Console.WriteLine(segment);
```

The detector evaluates 512 samples at a time. This implementation keeps up to 320 ms of pre-roll, starts at probability 0.5 and commits after 512 ms below 0.35 or approximately 20 seconds. A full-context pass replaces partial text on commit. Segment times include padding and are approximate.

### Compatibility

The supported target is the linked **fr-de TZF5** checkpoint. German was tested with human speech. French is selectable but unvalidated. Newer models with the same language pair can use different architectures.

Outstanding upstream features include other TZF versions and Zapformer, other language bundles, automatic language identification, contextual phrase biasing, VAD-based trimming of word times, learned endpoint and paragraph models, full writing rules, multithreaded scheduling and ARM-specific kernels. The streaming session policy is specific to this port. See [upstream TinyASR](https://github.com/dkaraush/tinyasr) for the full feature set.

## Can C# keep up with the Rust kernels?

We compared identical inputs using eight sets of weights from TinyASR’s French/German encoder and synthetic activations. On one virtualized AMD EPYC 9V74, our single-threaded C# layer produced bit-identical outputs with **1.359× throughput on AVX-512 VNNI** and **1.188× on AVX2** relative to the original Rust layer. The measurements include differences in buffer reuse. They cover individual layers only.

[Inspect the raw data](results) · [Reproduce the benchmark](bench/README.md) · [Read the methodology](RESULTS.md)

## INT4 inference

C# implementation of TinyASR's single-threaded INT4 linear layer with INT8 activations. It computes grouped, dynamically quantized A × Wᵀ with optional bias. It uses only .NET APIs. Rust is only needed to build the reference tools.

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
- Rust and the restricted benchmark fixture reader are used only by the comparison tools. The application uses its own TZF5 loader.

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
