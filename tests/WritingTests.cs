using TinyAsr;

internal static class WritingTests
{
    static void Check(string actual, string expected)
    {
        if (actual != expected) throw new Exception($"Expected '{expected}', got '{actual}'");
    }

    internal static void Run()
    {
        var writing = new Writing();
        Check(writing.Format("  "), "");
        Check(writing.Format("»hallo« sagte er! schön, dich zu sehen—"), "«Hallo» sagte er! Schön, dich zu sehen.");
        Check(writing.Format("«привет.» кто здесь?"), "«Привет.» Кто здесь?");
        Check(writing.Format("20th «unmatched"), "20th unmatched.");
        Check(writing.Format("ungepaart» und «offen"), "Ungepaart und offen.");
        Check(writing.Format("schon fertig?"), "Schon fertig?");
        var zh = new Writing("char", "。", "“”", "。？！", "，、；：");
        Check(zh.Format("«你好»，"), "“你好”。");
        Check(zh.Format("好的。"), "好的。");
        var chinese = Decoder.TimedWords(["▁「你", "好」", "42.5%", "𠀀。", "▁OK"], [(0, 9), (1, 15), (2, 20), (3, 25), (4, 33)], 24000, "char");
        Check(string.Join('|', chinese.Select(x => x.Text)), "「你|好」|42.5%|𠀀。|OK");
        if (chinese[0].Join || chinese[4].Join || chinese[1..4].Any(x => !x.Join) ||
            chinese[1].Start != TimeSpan.FromMilliseconds(280) || chinese[3].Start != TimeSpan.FromMilliseconds(680))
            throw new Exception("Invalid CJK timing or joining");
        var khmer = Decoder.TimedWords(["▁មក", "ដល់", "▁ម្មករ"], [(0, 9), (1, 14), (2, 22)], 32000, "khmer");
        Check(string.Join('|', khmer.Select(x => x.Text)), "មក|ដល់|ម្ម|ករ");
        var german = Decoder.TimedWords(["▁Welt", "schiff", ".", "▁neu"], [(0, 10), (1, 12), (2, 19), (3, 24)], 32000, "word");
        if (german.Length != 2 || german[0].Text != "Weltschiff." || german[0].End != TimeSpan.FromMilliseconds(200))
            throw new Exception("Word mode changed");
        var trimmed = Decoder.TimedWords(["▁Welt", "schiff"], [(0, 8), (1, 15)], 16000, "word",
            [false, false, true, true, true, false, false, false]);
        if (trimmed[0].Start != TimeSpan.FromMilliseconds(80) || trimmed[0].End != TimeSpan.FromMilliseconds(200))
            throw new Exception("Silence trimming changed the voiced interval");
        Console.WriteLine("Language punctuation, quotes, character and Khmer timing passed.");
    }
}
