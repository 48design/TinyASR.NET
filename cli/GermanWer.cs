using System.Text.RegularExpressions;

internal static class GermanWer
{
    internal static string[] Words(string text) => Regex.Matches(text.ToLowerInvariant(), "[a-zäöüß]+").Select(m => m.Value).ToArray();

    internal static int Distance(string[] reference, string[] actual)
    {
        int[] row = Enumerable.Range(0, actual.Length + 1).ToArray();
        foreach (string word in reference)
        {
            int diagonal = row[0]++;
            for (int j = 1; j < row.Length; j++)
            {
                int old = row[j];
                row[j] = Math.Min(1 + Math.Min(old, row[j - 1]), diagonal + (word == actual[j - 1] ? 0 : 1));
                diagonal = old;
            }
        }
        return row[^1];
    }
}
