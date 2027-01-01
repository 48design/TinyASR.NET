# Live transcription events

Use `StartLive` for revisable text and sentence commits. The recognizer and Silero detector run locally. Supply 16 kHz mono floating-point audio, in any packet size, and use one caller per recognizer at a time.

```csharp
using TinyAsr;

static void Listen(IEnumerable<float[]> microphoneBlocks, Action<LiveEvent> handle)
{
    using var model = new Recognizer("fr-de.tzf.gz", "de");
    var live = model.StartLive("silero_vad.onnx", new LiveOptions { BeamWidth = 4 });
    live.SetPhrases(["Münchhausen", "Weltschiff"]);

    foreach (var block in microphoneBlocks)
        foreach (var change in live.Push(block)) handle(change);
    foreach (var change in live.Finish()) handle(change);
}
```

Apply events in order. Keep the committed transcript and the current partial text separately.

| Event | How to display it |
|---|---|
| `LiveEvent.Partial(Open, Tail)` | Replace **both** partial arrays. Open contains the latest full-context pass. Tail contains newer, tentative streaming words. Empty arrays clear the preview. |
| `LiveEvent.Commit(Words)` | Append these words to the committed transcript. |
| `LiveEvent.Eou(At, Probability)` | Optional end-of-turn diagnostic from models with a trained head. This event alone does not finalize text. |
| `LiveEvent.Replace(Words)` | Replace all committed words at finish when paragraph formatting is active and there is enough text. |

Word times are relative to the session start. Insert spaces between words unless `Word.Join` is true. Paragraph breaks are included in the replacement word text. Repeated `Finish()` and subsequent `Push` calls return no events.

## Scheduling and options

Audio advances in 40 ms frames. Silero processes 32 ms blocks. The causal pass runs greedily. The default second pass revisits speech at pauses and at intervals of at least 3.2 seconds during continuous speech. Causal text still flows between these corrections. A slower CPU can delay the next correction. A slow device can switch to second-pass-only updates. Six and twelve silent frames trigger end-of-turn checks when supported. A prolonged pause commits the sentence after three seconds with a turn head or 1.6 seconds without one. Stable punctuation can commit a sentence earlier.

- `BeamWidth` selects the full-context beam from 1 to 16. The default is 4. Use 1 for greedy decoding.
- `RefreshInterval` sets the minimum delay between periodic corrections. Set `TimeSpan.FromMilliseconds(320)` for the upstream cadence. The accepted range is zero to 25 seconds. The scheduler enforces a floor of 320 ms or 640 ms in low CPU mode. Pauses can trigger earlier corrections, and the second-pass-only fallback uses the floor.
- `LowCpu` uses greedy refreshes, limits turn assessment to ten seconds and skips the first turn check. Full-context final passes use the requested width.
- `FastFinish` defaults to false. With an abrupt stop, true flushes the causal decoder and joins its latest words to the corrected prefix using nearby matching words and timestamps. A clipped word or punctuation may change. Context bias, a trained turn head or an inactive causal decoder require a full final pass. Eager sentence boundaries and paragraph formatting may still take time.
- `SetPhrases` and `SetContext` replace the current bias graph. The latter accepts weighted text sources. Pass an empty collection to clear it. Biasing applies to beam search only.
- `Paragraphs` accepts an optional `ParagraphModel`. The session retains committed words for final reformatting only when this is set.
- `Clock` accepts a monotonic seconds callback. Set `DecodeRtf` for deterministic testing instead of wall time. This fixes the estimated processing time as a fraction of audio duration and disables the streaming speed check.

The session follows [TinyASR's live worker](https://github.com/dkaraush/tinyasr/blob/caecfc07cc1ebc5cc13337642ae7641c56455a6d/src/session.rs). The C# port forces a boundary if the open region reaches 25 seconds to fit the 30-second full-context limit with four seconds of left context and an 800 ms silent tail. Timing, floating-point differences and this limit can affect event boundaries.


## Memory and latency

The open audio window uses a mirrored ring for contiguous FFT and VAD input. A session reserves about 7.5 MiB for that window and reusable feature storage. Zipformer corrections reuse log-mel frames and complete embedding tiles only where the absolute source frames and convolution context still match. Changes to pause compression invalidate the affected suffix. Self-attention still runs on the full open window.

The recognizer retains inference buffers and a beam workspace across sessions. It returns streaming history to its bounded pool at finish. The event arrays and word strings belong to the caller. Consume them and release old partials to keep memory bounded. Paragraph replacement intentionally retains committed words until the end of the session.

Run capture and inference on separate threads when a microphone callback has a hard deadline. Use one ordered consumer for a given recognizer. Push can block during sentence corrections. Fast finish reduces finalization time only. Neither mode guarantees a fixed response time.
