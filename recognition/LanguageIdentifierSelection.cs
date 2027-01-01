// Adapted from dkaraush/tinyasr src/lid/mod.rs, Apache-2.0.
namespace TinyAsr;

public sealed partial class LanguageIdentifier
{
    static string Rename(string code) => code switch { "ckb" => "ku-Sorani", "kmr" => "ku-Kurmanji", _ => code };

    int[][] RelatedLanguages(string[][] names)
    {
        if (names.All(a => a.Length == 0))
            foreach (var group in new[] { "uk ru be", "id ms", "bs hr sr", "cs sk", "da no nb nn", "hi ur mr", "bg mk", "zh yue", "th lo" })
            {
                var members = group.Split(' ');
                for (int i = 0; i < codes.Length; i++) if (members.Contains(codes[i])) names[i] = members;
            }
        return names.Select((list, i) => list.Select(tag => Array.FindIndex(codes,
            code => code.Equals(tag, StringComparison.OrdinalIgnoreCase))).Where(j => j >= 0 && i != j).ToArray()).ToArray();
    }

    static bool Allows(string candidate, string language)
    {
        static string Base(string s) => s.Split('-', '_')[0];
        return candidate.Equals(language, StringComparison.OrdinalIgnoreCase) ||
            Base(candidate).Equals(language, StringComparison.OrdinalIgnoreCase) ||
            candidate.Equals(Base(language), StringComparison.OrdinalIgnoreCase);
    }

    public float[] Restrict(ReadOnlySpan<float> probabilities, params string[] candidates)
    {
        if (probabilities.Length != codes.Length) throw new ArgumentException("Expected one probability per language.");
        bool[] allowed = codes.Select(code => candidates.Any(tag => Allows(tag, code))).ToArray();
        if (!allowed.Contains(true)) return probabilities.ToArray();
        int other = Array.IndexOf(codes, "other");
        var result = new float[codes.Length];
        for (int i = 0; i < codes.Length; i++)
        {
            int best = -1;
            if (allowed[i] || i == other) best = i;
            else foreach (int j in sisters[i])
                if (allowed[j] && (best < 0 || probabilities[j] >= probabilities[best])) best = j;
            if (best < 0) best = other;
            if (best >= 0) result[best] += probabilities[i];
        }
        float sum = result.Sum();
        if (sum > 0) for (int i = 0; i < result.Length; i++) result[i] /= sum;
        return result;
    }

    public LanguagePrediction? Detect(ReadOnlySpan<float> pcm, params string[] candidates)
    {
        if (pcm.IsEmpty) return null;
        var probabilities = Restrict(Predict(pcm), candidates);
        LanguagePrediction? result = null;
        for (int i = 0; i < codes.Length; i++)
        {
            string code = codes[i];
            string? tag = candidates.FirstOrDefault(c => Allows(c, code));
            if (candidates.Length == 0 ? code is "other" or "nospeech" : tag is null) continue;
            if (result == null || probabilities[i] >= result.Value.Probability)
                result = new(tag?.Length >= code.Length ? tag : code, probabilities[i]);
        }
        return result;
    }
}
