namespace TinyAsr;

public sealed partial class Recognizer
{
    public string Language => weights.Languages[lang];

    /// <summary>Pick one of the model's languages from a speech sample. The returned model owns its weights.</summary>
    public static Recognizer ForAudio(string modelPath, LanguageIdentifier identifier,
        ReadOnlySpan<float> pcm, int threads = 1)
    {
        ArgumentNullException.ThrowIfNull(identifier);
        if (pcm.IsEmpty) throw new ArgumentException("Expected a non-empty speech sample.", nameof(pcm));
        var weights = new Weights(modelPath, threads);
        try
        {
            var prediction = identifier.Detect(pcm, weights.Languages);
            if (prediction is not { } choice)
                throw new InvalidOperationException("No matching language was detected.");
            return new Recognizer(weights, choice.Code);
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }
}
