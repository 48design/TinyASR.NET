// Adapted from dkaraush/tinyasr model.rs, Apache-2.0.
using System.Globalization;
using System.Text;

namespace TinyAsr;

internal sealed partial class Weights
{
    internal bool IsZap => Config.GetValueOrDefault("arch") == 1;
    internal bool HasDuration => shapes.ContainsKey("joiner.duration_linear.weight");
    internal bool HasLstm => shapes.ContainsKey("decoder.lstm.weight_ih_l0");
    internal float[]? LanguageBias => values.GetValueOrDefault("lang_dec.weight");
    internal int Chunk => Config["chunk"];
    internal int Left => Config["left_context"];
    internal string[] Languages { get; private set; } = [];
    internal bool[][] Allowed { get; private set; } = [];
    internal bool ExclusiveBlocks { get; private set; }
    internal float VadOn { get; private set; }
    internal float VadOff { get; private set; }

    void ConfigureLanguages()
    {
        int count = Config["n_langs"], size = Config["lang_size"], shared = Config["shared"];
        if (count is < 1 or > 256 || size is < 0 or > 65536 || shared is < 0 or > 65536 ||
            shared + count * size > Pieces.Length || shapes["joiner.output_linear.weight"].Rows != Pieces.Length)
            throw new InvalidDataException("Vocabulary size does not match language blocks.");
        string[] legacy = ["en", "ru", "uk", "es", "it", "pt", "uz", "fa", "km"];
        Languages = new string[count];
        for (int i = 0; i < count; i++)
        {
            string key = $"lang.{i}";
            if (!Text.TryGetValue(key, out string? code))
            {
                int index = Config.GetValueOrDefault(key, count switch { 3 => i, 4 => i == 0 ? 0 : i + 2, _ => -1 });
                if ((uint)index >= legacy.Length) throw new InvalidDataException("Missing language codes.");
                code = legacy[index];
                if (code == "uk") Text[key + ".own"] = "ґҐ";
            }
            Languages[i] = code;
        }
        bool firstAll = Config.GetValueOrDefault("first_block_all", 1) != 0;
        ExclusiveBlocks = !firstAll && shared == 32 && size == 1024;
        var own = Enumerable.Range(0, count).Select(i =>
            Text.GetValueOrDefault($"lang.{i}.own", "").EnumerateRunes().ToHashSet()).ToArray();
        Allowed = new bool[count][];
        for (int i = 0; i < count; i++)
        {
            var excluded = own.SelectMany(s => s).Except(own[i]).ToHashSet();
            var allowed = Allowed[i] = new bool[Pieces.Length];
            for (int j = 0; j < allowed.Length; j++)
            {
                bool inBlock = j < shared || firstAll && j < shared + size ||
                    j >= shared + i * size && j < shared + (i + 1) * size;
                allowed[j] = inBlock && (excluded.Count == 0 || !Pieces[j].EnumerateRunes().Any(excluded.Contains));
            }
            if (!allowed[0]) throw new InvalidDataException("Blank token is unavailable.");
        }
        VadOn = Text.TryGetValue("vad_on", out var on) ? float.Parse(on, CultureInfo.InvariantCulture) : .5f;
        VadOff = Text.TryGetValue("vad_off", out var off) ? float.Parse(off, CultureInfo.InvariantCulture) : .7f * VadOn;
        if (!(VadOff >= 0 && VadOff <= VadOn && VadOn <= 1)) throw new InvalidDataException("Invalid VAD thresholds.");
    }
}
