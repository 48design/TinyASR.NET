# Paragraph and line breaks

[Download tinypar.tpar.gz](https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/tinypar.tpar.gz) from the pinned TinyASR release. The reader accepts both gzip and uncompressed TPAR4. SHA-256 of the compressed model is `e8b35212b43fd673de7fd86ced813fe44a2b126132a52b1c394d227e04917f4c`.

```csharp
using TinyAsr;

var model = new ParagraphModel("tinypar.tpar.gz");
string formatted = model.Format(transcript, "de");
```

The optional formatter runs after recognition. It consumes plain text, normalizes whitespace and returns plain text. It leaves the original word timestamps untouched. Use it with transcripts that separate words with spaces. For languages without spaces, provide pre-segmented sentences to `Predict`.

The model scores boundaries using three hashed character embeddings, lexical overlap, sentence features and the language tag. Formatting starts after 300 characters of sentence content. Full-text inference uses overlapping 60-sentence windows. The minimum paragraph length is two sentences and 180 characters, with a separate guard for long unbroken passages.

## Incremental output

```csharp
var formatter = model.StartStream("de");
foreach (var segment in committedSegments)
    Console.Write(formatter.Push(segment.Text));
```

Pass each committed piece exactly once at word boundaries. Returned text includes the separator before the new piece. A subsequent piece can finish the previous sentence. Supply optional upcoming text as the second argument to `Push` to improve context. The formatter remembers up to 44 sentences. Incremental and whole-text output can differ because future sentences affect the predictions.

## Raw predictions

`Predict(sentences, language, pauses)` accepts up to 64 strings and optional nullable pause lengths in seconds before each sentence. Each result contains space, line and paragraph probabilities for the boundary before that sentence. Ignore the first boundary when formatting.

A local comparison with the upstream Rust predictor on ten German test sentences yielded a maximum absolute difference below 0.000005 over 30 probabilities on AVX-512. The smoke test also covered a sentence split across two pieces and an overlapping 70-sentence batch. This checks implementation agreement on a small example. It does not measure linguistic quality.
