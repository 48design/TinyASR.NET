// Adapted from dkaraush/tinyasr context.rs tests under Apache-2.0.
using TinyAsr;

internal static class ContextTests
{
    static void Check(ContextGraph? graph, float expected, params int[] ids)
    {
        if (graph == null) throw new Exception("Missing context graph");
        int state = 0;
        float actual = 0;
        foreach (int id in ids)
        {
            var (next, change) = graph.Step(state, id);
            state = next;
            actual += change;
        }
        actual += graph.Finish(state);
        if (Math.Abs(expected - actual) > 1e-5f) throw new Exception($"Context score {actual} instead of {expected}");
    }

    internal static void Run()
    {
        string[] pieces = ["<blank>", "▁Welt", "schiff", "▁neu", "▁Neu", "▁welt", "▁Weltsch", "i", "ff", "▁alt", "▁test", "▁Alt", "<eou>", "▁Welt", "▁We", "ltschiff"];
        bool[] allowed = Enumerable.Repeat(true, pieces.Length).ToArray();
        var graph = ContextGraph.FromPhrases(pieces, allowed, ["Weltschiff", "Weltschiff", "neu alt"], 1.5f);
        Check(graph, 3, 1, 0, 2);
        Check(graph, 3, 5, 2);
        Check(graph, 3, 4, 11);
        Check(graph, 0, 1);
        Check(graph, 0, 1, 99);
        Check(graph, 0, 6, 7, 8, 8);
        Check(graph, 0, 14, 15);
        Check(graph, 3, 1, 3, 9);
        Check(graph, 6, 1, 2, 3, 9);
        var overlap = ContextGraph.FromPhrases(pieces, allowed, ["neu alt test", "alt neu"], 1);
        Check(overlap, 2, 3, 9, 3);
        Check(overlap, 3, 3, 9, 10);
        Check(overlap, 0, 3, 9);
        Check(ContextGraph.FromSources(pieces, allowed, [("Das «Weltschiff»", 2f)], float.NaN), 2.6f, 1, 2);
        if (ContextGraph.FromSources(pieces, allowed, [("test neu 1234 https://test.com", 1f)]) != null)
            throw new Exception("Common words and URLs must be ignored");
        allowed[2] = allowed[15] = allowed[7] = false;
        if (ContextGraph.FromPhrases(pieces, allowed, ["Weltschiff", " ", "🚀"]) != null)
            throw new Exception("Context escaped the language mask");
        Console.WriteLine("Context tokenization, case variants, scoring, fallback and refunds passed.");
    }
}
