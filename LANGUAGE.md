# Language identification

Use the optional [TinyLID v1 model](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/tinylid.bin.gz). The model loader accepts the compressed file or its decompressed binary. The compressed SHA-256 is `3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79`. The classifier runs locally on .NET with a 400-point FFT, INT4 projections, self-attention and attention pooling.

## Choose a recognizer language

Provide mono 16 kHz floating-point samples. For streaming, buffer a short sample containing speech, select the language, then feed the buffered sample to the recognizer before live audio.

```csharp
using TinyAsr;

using var lid = new LanguageIdentifier("tinylid.bin.gz");
using var recognizer = Recognizer.ForAudio("fr-de.tzf.gz", lid, speechSample);
Console.WriteLine(recognizer.Language);
var session = recognizer.StartStream();
session.Push(speechSample);
```

`ForAudio` considers only the languages in the selected ASR checkpoint and keeps the selected language for that recognizer. An explicit language is preferable when the language is already known.

## Inspect confidence

```csharp
var probabilities = lid.Predict(speechSample);
foreach (var entry in lid.Languages.Zip(probabilities).OrderByDescending(x => x.Second).Take(3))
    Console.WriteLine($"{entry.First} {entry.Second:P2}");

var choice = lid.Detect(speechSample, "fr", "de");
if (choice is { } p) Console.WriteLine($"{p.Code} {p.Probability:P2}");
```

- `Predict` returns the raw distribution in model order. Fast mode rounds up to the next 20 ms frame. `LanguageMode.Exact` pads to 30 seconds as in training. Both modes use at most the first 30 seconds.
- `Detect` selects the strongest eligible language. Without a candidate list the special classes `other` and `nospeech` are excluded from selection. Empty audio or an unrecognized candidate list yields null. A match can have low confidence even if only one candidate is listed.
- `Restrict(probabilities, "fr", "de")` redistributes excluded labels to their closest eligible relatives according to the model. Unrelated mass goes to `other` when available. `PredictResampled(samples, sampleRate)` accepts mono input from 1,000 to 768,000 Hz.
- `DetectSpeech(samples, detector, "fr", "de")` uses a dedicated `SpeechDetector` to skip silence. It resets the supplied detector. `LanguageIdentifier.SpeechRanges(samples, detector)` returns padded half-open sample intervals. Both expect 16 kHz audio.

## German verification

The same four [German test clips](SPEECH.md) were passed to the C# and Rust TinyLID predictors in Fast mode without VAD. The table shows raw probabilities before any candidate filtering.

| Clip suffix | C# de | Rust de | C# other | Rust other |
|---|---:|---:|---:|---:|
| 000000 | 0.2312 | 0.2321 | 0.6101 | 0.6082 |
| 000001 | 0.2817 | 0.2827 | 0.5431 | 0.5413 |
| 000002 | 0.2050 | 0.2048 | 0.5713 | 0.5711 |
| 000003 | 0.4353 | 0.4344 | 0.3311 | 0.3334 |

German ranked first among named languages for every clip. The raw top class was `other` for the first three in both implementations. The largest absolute difference across all 316 scores was 0.002344 on the test machine with AVX-512. This small, single-speaker check illustrates why callers should inspect confidence before trusting automatic language selection. Separate smoke checks covered silence rejection, speech extraction, 48 kHz resampling and Exact mode.
