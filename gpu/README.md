# TinyASR.NET experimental CUDA backend

[48DESIGN GmbH](https://www.48design.de/) develops this optional accelerator for the independent [C# port](https://github.com/48design/TinyASR.NET) of [TinyASR](https://github.com/dkaraush/tinyasr). The managed CPU package works on its own. This add-on brings in ILGPU 1.5.3 and the matching CPU API. Use .NET 11 with dynamic code generation and a compatible NVIDIA driver. Download your model separately.

```csharp
using TinyAsr;
using TinyAsr.Gpu;

using var cuda = IlgpuAccelerator.TryCreateCuda(out string? error);
if (error != null) Console.Error.WriteLine(error);
using var model = new Recognizer("fr-de.tzf", "de",
    new HardwareOptions { Accelerator = cuda, MaxThreads = 4 });
float[] samples = System.Runtime.InteropServices.MemoryMarshal
    .Cast<byte, float>(File.ReadAllBytes("german-16khz-mono-f32le.pcm")).ToArray();
Console.WriteLine(model.Transcribe(samples));
Console.WriteLine($"Completed device blocks = {model.AcceleratedFeedForwardBlocks}");
if (model.AcceleratorError != null) Console.Error.WriteLine(model.AcceleratorError);
```

Dispose the recognizer before the accelerator. Omit the accelerator to avoid CUDA initialization and VRAM use. Initialization can return null. Automatic selection may keep all work on the CPU. Numerical verification and fallback protect against initial mismatches and reported device errors. Small arithmetic differences can still affect later words. Compare your transcripts and end-to-end times before using this experimental backend.

See [hardware options](https://github.com/48design/TinyASR.NET/blob/main/HARDWARE.md) and [measurement notes](https://github.com/48design/TinyASR.NET/blob/main/GPU_PERFORMANCE.md). The published CPU preview.2 predates this API.
