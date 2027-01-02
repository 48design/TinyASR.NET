# TinyASR.NET

**Local speech recognition in C# for .NET 11.** Transcribe recordings, show live text and receive sentence commits with word timestamps. The CPU package runs offline without a Rust binary, ONNX Runtime or cloud API. Weights are a separate download.

[48DESIGN GmbH](https://www.48design.de/) maintains this independent port of [TinyASR by dkaraush](https://github.com/dkaraush/tinyasr) under [Apache 2.0](LICENSE).

[Quick start](#quick-start) · [Windows benchmark](windows/README.md) · [C# vs Rust](#live-benchmarks) · [Live sessions](LIVE.md) · [Long recordings](RECORDINGS.md) · [CPU tuning and CUDA](HARDWARE.md) · [Model caching](STARTUP.md)

## Quick start

Use the .NET 11 SDK and the full package ID **48DESIGN.TinyASR.NET**. The unprefixed NuGet package belongs to a different project. The C# namespace is `TinyAsr`.

```text
dotnet new console -n TinyAsrDemo -f net11.0
cd TinyAsrDemo
dotnet package add 48DESIGN.TinyASR.NET --version 0.1.0-preview.2
```

If the [NuGet preview](https://www.nuget.org/packages/48DESIGN.TinyASR.NET/0.1.0-preview.2) is unavailable, install the [locally built package](PACKAGING.md) or reference `recognition/TinyAsr.csproj` directly.

Replace `Program.cs` with this example. The two arguments are a model file and a short recording.

```csharp
using System.Runtime.InteropServices;
using TinyAsr;

using var recognizer = new Recognizer(args[0], "de");
var bytes = File.ReadAllBytes(args[1]);
var samples = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
Console.WriteLine(recognizer.Transcribe(samples, beamWidth: 4));
```

Download the [French/German model](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/fr-de.tzf.gz) and keep it compressed. Use a German clip of up to 30 seconds in **raw mono 16 kHz, little-endian float32 PCM** with samples between −1 and 1. WAV headers and encoded formats require decoding first.

```text
dotnet run -c Release -- fr-de.tzf.gz speech.pcm
```

On Windows, the [double-click benchmark](windows/README.md) downloads both models and twelve German recordings. After running it once, use the cached files directly in PowerShell.

```powershell
$cache = Join-Path $env:LOCALAPPDATA '48DESIGN\TinyASR.Benchmark\cache'
dotnet run -c Release -- "$cache\fr-de.tzf" "$cache\4705_13109_000003.pcm"
```

## Live benchmarks

The [benchmark runner](windows/README.md) replayed **187.55 seconds of German speech** from twelve recordings and nine speakers. All engines received identical audio decoded by Concentus, in 100 ms packets, with Silero and beam width four. This [single CPU run](results/runner-linux.tsv) used one virtual AMD EPYC 9V74 core on Debian 13 with .NET 11.0.1 and the [original Rust implementation](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d).

| Engine | Time | Throughput vs Rust | Median Finish | Word errors | WER |
|---|---:|---:|---:|---:|---:|
| Rust | 102.121 s | 1.000× | 945.4 ms | 44 / 416 | 10.58% |
| C# CPU | 89.147 s | 1.146× | 271.6 ms | 45 / 416 | 10.82% |
| C# CPU Fast | 28.217 s | 3.619× | 27.6 ms | 41 / 416 | 9.86% |

**Compare the first two rows for matching settings.** Both use a 320 ms correction interval and full finalization. C# processed 14.6% more audio per second with one additional word error. The Fast profile uses the default C# interval of 3.2 seconds and `FastFinish`. It performs fewer full-context passes and can change the last words. All engines can revise text at pauses. Timing affects this schedule and the resulting word error rate (WER).

Finish measures the time to close a session. The benchmark excludes initialization and device capture. It measures replay speed and latency for a small sample of read speech. Use the [Windows benchmark](windows/README.md) to compare your CPU, NVIDIA GPU and Rust on the same inputs. The CPU remains the default. On an RTX 4090, the original projection backend took 92.66 s versus 87.87 s on the CPU for matched live replay. The current source adds device-resident feed-forward blocks, calibration by shape and an opt-in DP4A kernel. See the [GPU measurements and validation plan](GPU_PERFORMANCE.md) before enabling CUDA. These changes are outside the published CPU preview.2.

For a physical comparison, extract the Windows benchmark and double-click **Benchmark-AB.cmd**. The report compares Rust, C# CPU, individual projections, whole blocks and automatic selection. It includes offline measurements at one and four threads, matched live and managed Fast modes. Run **Benchmark-Profile.cmd** separately for per-shape timings. Each run saves its own local result archive.

[Live methodology and raw measurements](LIVE_PERFORMANCE.md) · [Offline and greedy streaming results](PERFORMANCE.md) · [Beam search](BEAM.md) · [INT4 kernels](RESULTS.md)

## Choose an API

| Input and goal | Entry point |
|---|---|
| Microphone, revisable words and final sentences | [StartLive](LIVE.md) with Silero and optional TinyPar |
| Causal recognition with minimal processing | StartStream |
| Short utterance, up to 30 seconds | Transcribe or TranscribeWords |
| Long recording or incoming file chunks | [StartRecording or TranscribeRecordingWords](RECORDINGS.md) |
| One-time language selection | [Recognizer.ForAudio](LANGUAGE.md) |

## Recognize German speech

Use the [quick start](#quick-start) input format for each microphone block. Both compressed and uncompressed model files work. Load trusted model files only. Reuse a recognizer sequentially and use separate instances for concurrent processing.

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

For this checkpoint, the live encoder consumes 77 feature frames initially and advances by 64 frames (640 ms). It preserves the convolution, attention and decoder states across calls. Input blocks may be any length. `Text` contains the cumulative greedy output. Call `Finish()` once the microphone stops to flush delayed frames.

For a short utterance up to 30 seconds, call `model.Transcribe(pcm)` for greedy decoding or `model.Transcribe(pcm, beamWidth: 4)` for beam search. Full-context attention grows quadratically with duration.

For approximate word timestamps, call `model.TranscribeWords(pcm, beamWidth: 4)` offline (default width 1) or `session.GetWords()` during streaming and after `Finish()`. Each snapshot contains text, start and end times relative to the first sample. The algorithm groups SentencePiece tokens, shifts their 40 ms frame positions back by 320 ms and joins gaps of up to 120 ms. It clips times to the input duration. Pass a SpeechDetector to the offline overload to trim silent edges. The last word can change as new tokens arrive.

### Speech detection and second pass

Use [StartLive](LIVE.md) for the full event stream with partial corrections, stable sentence commits and optional end-of-turn probabilities. The simpler Conversation helper below uses fixed pause thresholds. Download [silero_vad.onnx.gz](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/silero_vad.onnx.gz). Use the same model instance as above.

```csharp
var conversation = new Conversation(model, "silero_vad.onnx.gz");
foreach (float[] block in microphoneBlocks)
{
    foreach (var segment in conversation.Push(block))
        Console.WriteLine(segment);
    Console.WriteLine(conversation.Partial);
}
foreach (var segment in conversation.Finish()) Console.WriteLine(segment);
```

The detector evaluates blocks of 512 samples. The French/German checkpoint uses up to 320 ms of pre-roll, starts at probability 0.5 and commits after 512 ms below the release threshold or about 20 seconds. A full-context pass replaces partial text on commit. Segment times include padding. Models with an end-of-turn head also evaluate the chance that the speaker has finished. Use `model.TranscribeTurn(pcm)` for that probability, which is null when no head is available.

### Recordings, context and text

```csharp
var detector = new SpeechDetector("silero_vad.onnx.gz");
foreach (var segment in model.TranscribeRecording(recording, detector))
    Console.WriteLine($"{segment.Start} {model.FormatText(segment.Text)}");

string biased = model.TranscribeWithPhrases(shortClip, ["Münchhausen", "Weltschiff"], beamWidth: 4);
string contextual = model.TranscribeWithContext(shortClip, [("Kapitel über das Weltschiff", 1f)]);
```

Supply a `ReadOnlyMemory<float>` for the whole recording or feed packets to [StartRecording](RECORDINGS.md). The iterator uses VAD and full-context passes, splits after long pauses or about 20 seconds of speech and accepts a cancellation token. A forced cut can split a word. Use a single utterance of at most 30 seconds for the other two examples. Context biasing applies to beam search, including live second passes. It rewards token prefixes and refunds incomplete matches when a hypothesis leaves the prefix. FormatText applies the language's capitalization, sentence end and quotation rules. For longer texts, [TinyPar](PARAGRAPHS.md) predicts line and paragraph breaks.

### Compatibility

| Tested checkpoint | Encoder | Decoder | Turn head | Live step |
|---|---|---|---|---|
| fr-de | Zipformer | LSTM/TDT | No | 640 ms |
| en-ru-uk | Zipformer | LSTM/TDT | Yes | 320 ms |
| en-es-it-pt | Zipformer | RNN-T | Yes | 320 ms |
| hu-fi-et | Zapformer | TDT, two convolutions | No | 320 ms |
| nl-sv-no-da-is-af | Zapformer | TDT, two convolutions | No | 320 ms |

The [pinned model directory](https://github.com/dkaraush/tinyasr/tree/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models) contains the weights. Pass the language code from the bundle or select it once with [TinyLID](LANGUAGE.md). The reader understands the TZF1–TZF7 headers. Tested files use TZF3, TZF5 and TZF7. Architecture and shape checks still apply. The test matrix covers model loading, decoding and packet boundaries. Only German on fr-de has a speech quality benchmark. The other four checkpoints were smoke-tested with German audio, which does not establish accuracy in their target languages.

The managed API targets the recognition functionality of [upstream API v10](https://github.com/dkaraush/tinyasr/blob/caecfc07cc1ebc5cc13337642ae7641c56455a6d/src/lib.rs). It exposes C# events and iterators. It has no C ABI or Rust runtime dependency. Floating-point kernels, endpoint timing and formatting can differ. The live worker limits an open region to 25 seconds. The recording worker prefers a sentence end or a pause near its 20-second limit.

### Threads and memory

The default is one thread. Use [HardwareOptions](HARDWARE.md) to calibrate a local worker count for different batch sizes. Use `new Recognizer(path, "de", threads: 2)` to parallelize large matrix projections. Most streaming steps stay below the built-in threshold. To use an existing scheduler, pass `parallelFor: (count, run) => Parallel.For(0, count, run)` with a thread count above one. The callback must execute each index once, wait for every task and return synchronously. Do not retain the callback or reenter the recognizer. Use separate recognizers for concurrent calls.

The isolated INT4 layer has no managed allocations after warm-up. Full recognition still allocates. The encoder reuses buffers across different utterance lengths. See [memory measurements](PERFORMANCE.md#why-change-buffer-reuse).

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

For the optional integration tests use the German MLS clip 4705_13109_000003 from [the speech comparison](SPEECH.md) in raw float format. Place the five compressed TZF files named above, tinylid.bin.gz and tinypar.tpar.gz in the models directory. Supply the Silero model separately.

```text
dotnet tests/bin/Release/net11.0/Tests.dll models/fr-de.tzf.gz de3.pcm silero_vad.onnx.gz models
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

- Automatic selection prefers AVX-512 VNNI, then 256-bit VNNI, AVX2, Vector128 and scalar. The Vector128 path supports ARM SDOT, SSSE3 and portable SIMD. The ARM-specific instructions have not been tested on hardware. Pass a Kernel value to force a supported path.
- NativeMemory.AlignedAlloc reserves 64-byte-aligned weight storage owned by a SafeHandle. The workspace rents a single `ArrayPool<int>` buffer for 32 activation rows, scales and offset corrections.
- Packing adds the unsigned zero point once and maps four consecutive K values to each output lane. The two-panel AVX-512 path reuses each activation broadcast across 32 outputs.
- The AVX2 path corrects two int16 sub-sums independently for groups up to 64. Each corrected lane is bounded by 32 × 8 × 127 = 32,512. Larger groups widen partial sums every 32 inputs. Vector128 operations reduce maxima and pack quantized values.
- The layer retains the original group rescaling and floating-point addition order. The caller supplies output spans. There are no per-call buffer rentals or native allocations in Multiply.
- Rust and the restricted benchmark fixture reader are used only by the comparison tools. The application uses its own TZF loader.

## Credits

[48DESIGN GmbH](https://www.48design.de/) develops the .NET implementation on [GitHub](https://github.com/48design/TinyASR.NET). The recognition architecture, model format and reference implementation come from [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr). This independent project is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE.md) for the exact upstream revision and changes.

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
