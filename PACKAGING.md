# TinyASR.NET CPU package

The local preview targets .NET 11. One package provides `TinyAsr.dll`, `TinyAsr.Audio.dll` and `TinyAsr.Int4.dll` under `lib/net11.0`. It has no NuGet dependencies. The archive includes the README, Apache 2.0 license and third-party notices. The optional [GPU project](HARDWARE.md), CLI and model weights are separate.

## Pack and install locally

Run these commands from the repository root with the .NET 11 SDK. The temporary consumer restores from the local feed into a fresh package cache so a previous build with the same version cannot mask a packaging problem.

```bash
feed="$PWD/artifacts/packages"
dotnet pack recognition/TinyAsr.csproj -c Release -o "$feed"

cd "$(mktemp -d)"
export NUGET_PACKAGES="$PWD/packages"
dotnet new console --name Probe --framework net11.0 --no-restore
cd Probe
dotnet package add TinyASR.NET --version 0.1.0-preview.1 --no-restore
dotnet restore --source "$feed"
```

This creates a local preview only. Use a new version for each distributed build.

## Verify recognition

Replace `Probe/Program.cs` with the following code. Use the [German model](README.md#recognize-german-speech), a short recording in raw 16 kHz mono float32 little-endian PCM and the [Silero model](LIVE.md). Supply trusted model files and check their individual licenses.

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

```bash
dotnet run -c Release --no-restore -- /path/fr-de.tzf /path/de3.pcm /path/silero.onnx
```

The first line contains the offline transcript. The following lines show live commits from 100 ms input blocks and the final flush. The two decoding modes can choose different words. For an interactive display, also handle partial hypotheses and replacements as described in [Live sessions](LIVE.md).
