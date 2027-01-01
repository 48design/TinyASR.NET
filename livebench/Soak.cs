using System.Diagnostics;
using System.Runtime.InteropServices;
using TinyAsr;

static class Soak
{
    internal static void Run(string[] args)
    {
        if (args.Length != 5) throw new ArgumentException("Expected --soak model.tzf silero.onnx clip.pcm minutes");
        using var model = new Recognizer(args[1], "de");
        var live = model.StartLive(args[2]);
        var bytes = File.ReadAllBytes(args[3]);
        if (bytes.Length == 0 || bytes.Length % 4 != 0) throw new InvalidDataException(args[3]);
        var pcm = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
        int minutes = int.Parse(args[4]);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(minutes);
        var cycle = new float[pcm.Length + 35200];
        pcm.CopyTo(cycle);
        int words = 0, partials = 0, offset = 0;
        var timer = Stopwatch.StartNew();
        void Count(LiveEvent[] events)
        {
            foreach (var e in events)
                if (e is LiveEvent.Commit(var ws)) words += ws.Length;
                else if (e is LiveEvent.Partial) partials++;
        }
        Console.WriteLine("minute\twall_ms\twords\tpartials\tmanaged_live_bytes\tworking_set_bytes\tallocated_bytes");
        for (int minute = 1; minute <= minutes; minute++)
        {
            for (int remaining = 960000; remaining > 0;)
            {
                int n = Math.Min(remaining, Math.Min(1600, cycle.Length - offset));
                Count(live.Push(cycle.AsSpan(offset, n)));
                remaining -= n;
                offset = (offset + n) % cycle.Length;
            }
            if (minute == minutes) Count(live.Finish());
            long retained = GC.GetTotalMemory(true);
            Console.WriteLine($"{minute}\t{timer.ElapsedMilliseconds}\t{words}\t{partials}\t{retained}\t{Environment.WorkingSet}\t{GC.GetTotalAllocatedBytes(true)}");
        }
    }
}
