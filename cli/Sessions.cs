using System.Runtime.InteropServices;
using System.Text;
using TinyAsr;

static class Sessions
{
    internal static void Compare(Recognizer model, string vadPath, string[] paths)
    {
        var detector = new SpeechDetector(vadPath);
        foreach (var path in paths)
        {
            var pcm = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path).AsSpan());
            var recorded = new List<Word>();
            var committed = new List<Word>();
            int partials = 0;
            void Collect(LiveEvent[] events)
            {
                foreach (var ev in events)
                {
                    switch (ev)
                    {
                        case LiveEvent.Commit(var words): committed.AddRange(words); break;
                        case LiveEvent.Partial: partials++; break;
                        case LiveEvent.Replace(var words): committed = [.. words]; break;
                    }
                }
            }

            using var file = model.StartRecording(detector);
            for (int i = 0; i < pcm.Length; i += 1600)
                foreach (var piece in file.Push(pcm.Slice(i, Math.Min(1600, pcm.Length - i))))
                    recorded.AddRange(piece.Words);
            foreach (var piece in file.Finish()) recorded.AddRange(piece.Words);
            var live = model.StartLive(vadPath);
            for (int i = 0; i < pcm.Length; i += 1600)
                Collect(live.Push(pcm.Slice(i, Math.Min(1600, pcm.Length - i))));
            Collect(live.Finish());
            Console.WriteLine($"{path}\tfile\t0\t{Render(recorded)}");
            Console.WriteLine($"{path}\tlive\t{partials}\t{Render(committed)}");
        }
    }

    static string Render(List<Word> words)
    {
        var text = new StringBuilder();
        foreach (var word in words)
        {
            if (text.Length != 0 && !word.Join) text.Append(' ');
            text.Append(word.Text);
        }
        return text.ToString();
    }
}
