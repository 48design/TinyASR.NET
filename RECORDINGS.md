# Transcribing long recordings

The recording API runs full-context recognition on a sliding window of mono 16 kHz floating-point PCM. It yields committed pieces with absolute word times. The input may be much longer than the 30-second limit of a single full-context pass.

## In-memory audio

```csharp
using TinyAsr;

using var recognizer = new Recognizer("fr-de.tzf.gz", "de");
var detector = new SpeechDetector("silero_vad.onnx");
foreach (var piece in recognizer.TranscribeRecordingWords(samples, detector, beamWidth: 1))
{
    Console.WriteLine($"{piece.Start} – {piece.End}  {piece.Text}");
    foreach (var word in piece.Words)
        Console.WriteLine($"{word.Start}  {word.Text}");
}
```

`TranscribeRecordingWords` and `StartRecording` default to beam width 4, matching the upstream default. Use width 1 for greedy decoding. The existing `TranscribeRecording(samples, detector)` convenience method still defaults to width 1 and returns segments. Segment intervals now cover the first to last emitted word. The iterator checks a cancellation token between chunks and before decoding. A running inference pass completes before cancellation takes effect.

## Incremental audio with paragraphs

```csharp
var paragraphs = new ParagraphModel("tinypar.tpar.gz");
using var recording = recognizer.StartRecording(detector, beamWidth: 4, paragraphs: paragraphs);
recording.SetContextPhrases(["Prüfprotokoll", "Produktionsplanung"]);

foreach (float[] packet in audioPackets)
{
    foreach (var piece in recording.Push(packet))
        Console.Write(piece.Text);
}
foreach (var piece in recording.Finish())
    Console.Write(piece.Text);
```

- Feed each packet exactly once. Packets may end inside a 40 ms frame. The final flush pads the last partial frame and keeps timestamps within the actual duration. Repeated flushes and input after the final flush yield no pieces.
- Use one recognizer and detector per active recording. The detector is reset on start and finish or disposal. If a call is cancelled, dispose the session.
- `Duration` tracks samples received. `Position` tracks the next undecoded position. `BufferedSamples` reports retained PCM samples. Feed bounded packets and consume returned pieces promptly to limit memory use.
- Context biasing requires a beam of at least two. The alternative `SetContext` accepts weighted text sources. An empty list clears the current bias.
- With [TinyPar](PARAGRAPHS.md), concatenate piece text directly. Each piece includes its preceding separator. Line and paragraph breaks appear as zero-duration entries in `Words`. `Word.Join` means concatenate without a space. Once there is enough text for paragraphing, output may wait for up to four additional pieces. Without TinyPar each piece is standalone.

## Boundaries and timing

Silero receives 512-sample blocks and provides speech flags for 640-sample frames. If the checkpoint contains an end-of-turn head, it assesses the turn 240 ms into a pause after another 240 ms confirms silence. Three seconds of silence also ends a piece. The recording path allows another second for timing lookahead before emitting a non-final piece.

After 20 seconds from speech onset, the recognizer prefers a sentence end, then the longest inter-word gap. It retains one or four seconds of left context respectively, reprocesses the remaining speech and discards words from the context. Long internal pauses are compressed to 800 ms at each edge. A frame map restores original time coordinates. Word times are estimates with 40 ms resolution.

The C# path retains up to one second of leading silence across packets, clips times to the actual input and uses the selected beam path to score a turn. These choices and numerical differences can affect boundaries. For low-latency partial results use the live streaming API.

## Verification

A local check used [German clip 000003](SPEECH.md) five times, with four seconds of silence after each of the first two copies. This 61.25-second composite tests silence, mid-sentence cuts and overlap. Both the pinned Rust file API and C# received 701-sample packets with greedy decoding and TinyPar. Both produced four pieces. Word choices and paragraph breaks differed. Corresponding piece start and end times differed by at most 80 ms. This repeated excerpt is a regression fixture, not an independent accuracy sample.
