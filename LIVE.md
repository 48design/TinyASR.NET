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

Audio advances in 40 ms frames. Silero processes 32 ms blocks. The causal pass runs greedily. The second pass revisits speech at pauses and typically every 320 ms, with a CPU-dependent delay. A slow device can switch to second-pass-only updates. Six and twelve silent frames trigger end-of-turn checks when supported. A prolonged pause commits the sentence after three seconds with a turn head or 1.6 seconds without one. Stable punctuation can commit a sentence earlier.

- `BeamWidth` selects the full-context beam from 1 to 16. The default is 4. Use 1 for greedy decoding.
- `LowCpu` uses greedy refreshes every 640 ms or later, limits turn assessment to ten seconds and skips the first turn check. Final passes use the requested width.
- `SetPhrases` and `SetContext` replace the current bias graph. The latter accepts weighted text sources. Pass an empty collection to clear it. Biasing applies to beam search only.
- `Paragraphs` accepts an optional `ParagraphModel`. The session retains committed words for final reformatting only when this is set.
- `Clock` accepts a monotonic seconds callback. Set `DecodeRtf` for deterministic testing instead of wall time. This fixes the estimated processing time as a fraction of audio duration and disables the streaming speed check.

The session follows [TinyASR's live worker](https://github.com/dkaraush/tinyasr/blob/caecfc07cc1ebc5cc13337642ae7641c56455a6d/src/session.rs). The C# port forces a boundary if the open region reaches 25 seconds to fit the 30-second full-context limit with four seconds of left context and an 800 ms silent tail. Timing, floating-point differences and this limit can affect event boundaries.
