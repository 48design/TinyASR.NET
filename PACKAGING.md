# TinyASR.NET CPU package

[48DESIGN GmbH](https://www.48design.de/) packages this independent [TinyASR](https://github.com/dkaraush/tinyasr) port as **[48DESIGN.TinyASR.NET](https://www.nuget.org/packages/48DESIGN.TinyASR.NET/0.1.0-preview.2)**. The package ID includes the company prefix. The C# namespace remains `TinyAsr`. The unprefixed NuGet package is a separate project.

The .NET 11 package contains `TinyAsr.dll`, `TinyAsr.Audio.dll` and `TinyAsr.Int4.dll` under `lib/net11.0`. It has no NuGet dependencies. The archive includes the [package README](recognition/README.md), icon, Apache 2.0 license and third-party notices. The optional [GPU project](HARDWARE.md), [Windows benchmark](windows/README.md), CLI and model weights are separate.

## Install from a local feed

Use the [Quick start](README.md#quick-start) for a published version. To try the preview directly from a local `.nupkg`, put the file in an empty folder. In a .NET 11 project, point the package manager at that folder.

```text
dotnet package add 48DESIGN.TinyASR.NET --version 0.1.0-preview.3 --source "C:\Packages"
```

## Build and verify a local package

From the repository root, run these PowerShell commands with the .NET 11 SDK. The sample creates an isolated project and package cache so a prior build with the same version cannot mask a packaging problem.

```powershell
$feed = Join-Path $PWD 'artifacts/packages'
dotnet pack recognition/TinyAsr.csproj -c Release -o $feed
$probe = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
dotnet new console -o $probe -n Probe -f net11.0 --no-restore
Set-Location $probe
dotnet package add 48DESIGN.TinyASR.NET --version 0.1.0-preview.3 --no-restore
dotnet restore --source $feed --packages ./packages
```

## Verify recognition

Replace `Program.cs` with the following code. Use the [German model](README.md#recognize-german-speech), a short recording in raw 16 kHz mono float32 little-endian PCM and the [Silero model](LIVE.md). Supply trusted model files and check their individual licenses.

```csharp
using System.Runtime.InteropServices;
using TinyAsr;

using var recognizer = new Recognizer(args[0], "de");
var samples = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[1]).AsSpan());
Console.WriteLine(recognizer.Transcribe(samples));

var session = recognizer.StartLive(args[2]);
while (!samples.IsEmpty)
{
    int count = Math.Min(1600, samples.Length);
    PrintCommits(session.Push(samples[..count]));
    samples = samples[count..];
}
PrintCommits(session.Finish());

static void PrintCommits(IEnumerable<LiveEvent> events)
{
    foreach (var e in events)
        if (e is LiveEvent.Commit(var words))
            Console.WriteLine(string.Join(" ", words.Select(w => w.Text)));
}
```

After running the [Windows benchmark](windows/README.md) once, use its cached inputs or substitute the paths to your own files.

```powershell
$cache = Join-Path $env:LOCALAPPDATA '48DESIGN\TinyASR.Benchmark\cache'
dotnet run -c Release --no-restore -- "$cache\fr-de.tzf" "$cache\4705_13109_000003.pcm" "$cache\silero_vad.onnx"
```

The first line contains the offline transcript. The following lines show live commits from 100 ms input blocks and the final flush. The two decoding modes can choose different words. For an interactive display, also handle partial hypotheses and replacements as described in [Live sessions](LIVE.md).

## Local CUDA preview

The source builds **0.1.0-preview.3** for both packages. The published CPU preview.2 predates the block interface. Build both from the same checkout and use an isolated package cache when iterating on a version.

```powershell
$feed = Join-Path $PWD 'artifacts/packages'
dotnet pack recognition/TinyAsr.csproj -c Release -o $feed
dotnet pack gpu/TinyAsr.Gpu.csproj -c Release -o $feed
dotnet new console -n CudaProbe -f net11.0 --no-restore -o ./artifacts/CudaProbe
Set-Location ./artifacts/CudaProbe
dotnet package add 48DESIGN.TinyASR.NET.Cuda --version 0.1.0-preview.3 --no-restore
dotnet restore --packages ../probe-cache --source $feed --source https://api.nuget.org/v3/index.json
```

Use the [CUDA sample](gpu/README.md) with a local model. The add-on depends on the CPU package and ILGPU. Applications that need their GPU for other work can reference just the CPU package. Keep both previews local until the [hardware validation](GPU_PERFORMANCE.md) is complete.
