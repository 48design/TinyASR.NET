namespace TinyAsr;

internal sealed partial class Weights
{
    Decoder.BeamWorkspace? beamWorkspace;
    internal Decoder.BeamWorkspace Beam => beamWorkspace ??= new();
}

internal sealed partial class Decoder
{
    private Decoder(Decoder source)
    {
        w = source.w;
        lang = source.lang;
    }

    private void Restore(Decoder source, int token)
    {
        prev = source.prev;
        if (w.IsZap) source.context.CopyTo(context, 0);
        if (w.HasLstm)
        {
            source.h.CopyTo(h, 0);
            source.cell.CopyTo(cell, 0);
        }
        Advance(token);
    }

    internal readonly record struct Path(int Prefix, int Parent, int Pending, float Score, int Context, int Tail);
    readonly record struct Emission(int Token, int Frame, int Previous);

    // Reused sequentially by one recognizer. Token prefixes identify recurrent
    // states, while the independent emission chain keeps each alignment's times.
    internal sealed class BeamWorkspace
    {
        const int Capacity = 128;
        readonly Dictionary<(int Parent, int Token), int> prefixes = [];
        readonly List<Emission> history = [];
        readonly Dictionary<int, Decoder> states = [];
        readonly Stack<Decoder> spare = [];
        readonly HashSet<int> needed = [];
        readonly List<List<Path>> buckets = [];
        internal readonly List<Path> Even = [], Odd = [];
        internal int Reach;
        int language = -1;
        internal int[] Allowed { get; private set; } = [];

        internal void Begin(Decoder root, int bucketCount)
        {
            if (language != root.lang)
            {
                language = root.lang;
                bool[] mask = root.w.Allowed[language];
                Allowed = Enumerable.Range(0, mask.Length).Where(i => mask[i]).ToArray();
            }
            prefixes.Clear();
            history.Clear();
            Even.Clear();
            Odd.Clear();
            Reach = 0;
            while (buckets.Count < bucketCount) buckets.Add([]);
            foreach (var bucket in buckets) bucket.Clear();
            foreach (var (key, state) in states)
                if (key != 0 && state.lang == root.lang) spare.Push(state);
            states.Clear();
            states[0] = root;
        }

        internal List<Path> Bucket(int index) => buckets[index];

        internal Decoder Get(Path path)
        {
            if (states.TryGetValue(path.Prefix, out var state)) return state;
            var parent = states[path.Parent];
            if (!spare.TryPop(out state) || state.lang != parent.lang) state = new(parent);
            state.Restore(parent, path.Pending);
            states[path.Prefix] = state;
            return state;
        }

        // Keep only states reachable by a pending hypothesis when the cache
        // fills. A TDT jump can keep a parent alive for several future frames.
        internal void Compact(int first, int last, List<Path>? active = null)
        {
            if (states.Count < Capacity) return;
            needed.Clear();
            if (active != null) Mark(active);
            else for (int i = first; i <= last; i++) Mark(buckets[i]);
            foreach (var (key, state) in states)
            {
                if (key == 0 || needed.Contains(key)) continue;
                spare.Push(state);
                states.Remove(key);
            }
        }

        void Mark(List<Path> bucket)
        {
            foreach (var path in bucket)
                needed.Add(states.ContainsKey(path.Prefix) ? path.Prefix : path.Parent);
        }

        internal void Append(List<Path> bucket, Path path, int id, int frame, float score, int context)
        {
            int prefix = path.Prefix;
            if (id != 0 && !prefixes.TryGetValue((path.Prefix, id), out prefix))
            {
                prefix = prefixes.Count + 1;
                prefixes.Add((path.Prefix, id), prefix);
            }
            for (int j = 0; j < bucket.Count; j++)
            {
                var old = bucket[j];
                if (old.Prefix != prefix) continue;
                float best = MathF.Max(old.Score, score);
                bucket[j] = old with { Score = best + MathF.Log(1 + MathF.Exp(MathF.Min(old.Score, score) - best)) };
                return;
            }
            if (id == 0) bucket.Add(path with { Score = score, Context = context });
            else
            {
                history.Add(new(id, frame, path.Tail));
                bucket.Add(new(prefix, path.Prefix, id, score, context, history.Count));
            }
        }

        internal void Collect(List<Path> finished, ContextGraph? context, List<(int Token, long Frame)> output)
        {
            var best = finished[0];
            float score = float.NegativeInfinity;
            foreach (var path in finished)
            {
                float value = path.Score + (context?.Finish(path.Context) ?? 0);
                if (value <= score) continue;
                score = value;
                best = path;
            }
            for (int index = best.Tail; index != 0;)
            {
                var node = history[index - 1];
                if (node.Token != 12) output.Add((node.Token, node.Frame));
                index = node.Previous;
            }
            output.Reverse();
        }
    }
}
