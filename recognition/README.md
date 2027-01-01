# TinyASR.NET

[48DESIGN GmbH](https://www.48design.de/) develops this independent C# port of [TinyASR by dkaraush](https://github.com/dkaraush/tinyasr). Transcribe speech locally on .NET 11, stream microphone samples or obtain word timestamps. The CPU package has no external NuGet dependencies. It runs offline once the model files are available.

[Source code](https://github.com/48design/TinyASR.NET) · [API examples](https://github.com/48design/TinyASR.NET/blob/main/README.md) · [Report an issue](https://github.com/48design/TinyASR.NET/issues)

## Quick start

Create a .NET 11 console app and install the full package ID.

```text
dotnet new console -n TinyAsrDemo -f net11.0
cd TinyAsrDemo
dotnet package add 48DESIGN.TinyASR.NET --version 0.1.0-preview.2
```

Download the [French/German model](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/fr-de.tzf.gz). Keep the file compressed. Supply up to 30 seconds of raw 16 kHz mono float32 little-endian PCM with samples between −1 and 1. Decode WAV or compressed audio before passing samples to TinyASR.NET.

Replace `Program.cs` with the following code.

```csharp
using System.Runtime.InteropServices;
using TinyAsr;

using var recognizer = new Recognizer(args[0], "de");
var bytes = File.ReadAllBytes(args[1]);
var samples = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
Console.WriteLine(recognizer.Transcribe(samples, beamWidth: 4));
```

```text
dotnet run -c Release -- fr-de.tzf.gz speech.pcm
```

The [Windows benchmark](https://github.com/48design/TinyASR.NET/blob/main/windows/README.md) can download the models and German speech examples for you. The [repository Quick start](https://github.com/48design/TinyASR.NET#quick-start) shows how to reuse those files.

## Live transcription

For causal text, call `recognizer.StartStream()`, feed audio with `Push`, read `Text` and call `Finish()` to flush the decoder. For sentence commits and corrections, download the [Silero detector](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/silero_vad.onnx.gz) and use [StartLive](https://github.com/48design/TinyASR.NET/blob/main/LIVE.md). For longer audio files, use [StartRecording](https://github.com/48design/TinyASR.NET/blob/main/RECORDINGS.md). Reuse a recognizer for sequential work and use separate instances for concurrent calls.

## Performance

A single-threaded CPU replay of 187.55 seconds of German speech measured 90.03 seconds in C# and 106.83 seconds in Rust at the same 320 ms correction interval. The default C# interval of 3.2 seconds reduces work during continuous speech. See [measurements for all four profiles](https://github.com/48design/TinyASR.NET/blob/main/LIVE_PERFORMANCE.md) for speed, latency, word errors and limitations. The [experimental CUDA module](https://github.com/48design/TinyASR.NET/blob/main/HARDWARE.md) is available separately.

## License

TinyASR.NET uses [Apache 2.0](https://github.com/48design/TinyASR.NET/blob/main/LICENSE). See the [third-party notices](https://github.com/48design/TinyASR.NET/blob/main/NOTICE.md) for attribution. Model weights are distributed separately. Check the terms for each model you use.
