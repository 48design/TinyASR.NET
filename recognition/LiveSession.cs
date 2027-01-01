// Adapted from dkaraush/tinyasr session.rs, Apache-2.0.
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace TinyAsr;

public sealed record LiveOptions
{
    public int BeamWidth { get; init; } = 4;
    /// <summary>Minimum spacing for mid-sentence corrections. Pauses can trigger an earlier pass.</summary>
    public TimeSpan RefreshInterval { get; init; } = TimeSpan.FromSeconds(3.2);
    /// <summary>Complete an interrupted utterance from the causal stream. May change the last words.</summary>
    public bool FastFinish { get; init; }
    public bool LowCpu { get; init; }
    public Func<double>? Clock { get; init; }
    public double? DecodeRtf { get; init; }
    public ParagraphModel? Paragraphs { get; init; }
}

public abstract record LiveEvent
{
    public sealed record Partial(Word[] Open, Word[] Tail) : LiveEvent;
    public sealed record Commit(Word[] Words) : LiveEvent;
    public sealed record Replace(Word[] Words) : LiveEvent;
    public sealed record Eou(TimeSpan At, float Probability) : LiveEvent;
}

internal sealed partial class Decoder
{
    internal List<(int Token, long Frame)> LiveTokens => emissions;
    internal void DiscardLiveText() => text.Clear();
}

public sealed partial class Recognizer
{
    public LiveSession StartLive(string vadPath, LiveOptions? options = null) =>
        new(this, new SpeechDetector(vadPath), options ?? new());

    public sealed partial class LiveSession
    {
        const int FrameSize = 640, FramesPerSecond = 25;
        readonly Recognizer model;
        readonly Session stream;
        readonly LiveOptions options;
        readonly SpeechDetector detector;
        readonly Writing writing;
        readonly float[] partialFrame = new float[FrameSize];
        readonly AudioRing audio = new(30 * 16000);
        readonly LiveFeatures cache = new();
        readonly List<long> frameMap = new(750);
        internal int ReusedMelFrames => cache.ReusedMelFrames;
        internal int ReusedEmbeddingRows => cache.ReusedEmbeddingRows;
        readonly List<bool> voiced = [];
        readonly List<LiveEvent> events = [];
        readonly List<Word> committed = [];
        readonly List<(int Token, long Frame)> streamTokens = [];
        ContextGraph? graph;
        int filled, quiet, observedTokens, heard, commits;
        long pos, origin, turnStart, openStart, lastEnd, decodedAt, vadSamples, received;
        int leftContext;
        bool closed, speaking, spoke, endTurn, unfinished, dirty, skipStream, ended = true;
        double gap, streamSeconds;
        string[]? shownOpen, shownTail;
        readonly int refresh;
        int lastBeam;
        public string Language => model.weights.Languages[model.lang];

        internal LiveSession(Recognizer model, SpeechDetector detector, LiveOptions options)
        {
            if (options.BeamWidth is < 1 or > 16) throw new ArgumentOutOfRangeException(nameof(options.BeamWidth));
            if (options.DecodeRtf is double rtf && (!double.IsFinite(rtf) || rtf < 0))
                throw new ArgumentOutOfRangeException(nameof(options.DecodeRtf));
            if (options.RefreshInterval < TimeSpan.Zero || options.RefreshInterval > TimeSpan.FromSeconds(25))
                throw new ArgumentOutOfRangeException(nameof(options.RefreshInterval));
            refresh = (int)Math.Ceiling(options.RefreshInterval.TotalSeconds * FramesPerSecond);
            this.model = model;
            this.detector = detector;
            this.options = options;
            stream = model.StartStream();
            writing = Writing.For(model.weights, model.lang);
        }

        public void SetPhrases(IEnumerable<string> phrases, float score = 1.3f) =>
            graph = ContextGraph.FromPhrases(model.weights.Pieces, model.weights.Allowed[model.lang], phrases, score);

        public void SetContext(IEnumerable<(string Text, float Weight)> sources, float score = 1.3f) =>
            graph = ContextGraph.FromSources(model.weights.Pieces, model.weights.Allowed[model.lang], sources, score);

        double Now() => options.Clock?.Invoke() ?? Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;
        double Elapsed(double start, int samples) => options.DecodeRtf is double ratio
            ? samples / 16000d * ratio : Math.Max(0, Now() - start);
        TimeSpan At(long frame) => TimeSpan.FromTicks(Math.Min(received, frame * FrameSize) * 625);

        LiveEvent[] Drain()
        {
            var result = events.ToArray();
            events.Clear();
            return result;
        }

        public LiveEvent[] Push(ReadOnlySpan<float> pcm)
        {
            if (closed) return [];
            while (!pcm.IsEmpty)
            {
                int count = Math.Min(FrameSize - filled, pcm.Length);
                pcm[..count].CopyTo(partialFrame.AsSpan(filled));
                pcm = pcm[count..];
                filled += count;
                received += count;
                if (filled != FrameSize) continue;
                Frame(filled);
                filled = 0;
            }
            return Drain();
        }

        bool RequiresFinalPass => dirty || lastBeam != options.BeamWidth || (decodedAt != pos && decodedAt < pos - quiet + 8);

        public LiveEvent[] Finish()
        {
            if (closed) return [];
            closed = true;
            if (filled > 0)
            {
                Array.Clear(partialFrame, filled, FrameSize - filled);
                Frame(filled);
            }
            if (spoke && RequiresFinalPass)
            {
                if (options.FastFinish && !skipStream && graph == null && !model.HasTurnHead)
                    FinishStreamTail();
                else Redecode(true);
            }
            if (open.Count != 0 && CanClose(open[^1].Text) && AssessTurn(true) is float p)
                open[^1] = open[^1] with { Text = Close(open[^1].Text, p > .5f) };
            Freeze(open.Count, pos, 0);
            ClearTail();
            Display();
            ReplaceParagraphs();
            stream.encoder.ReleaseHistory();
            return Drain();
        }

        void FinishStreamTail()
        {
            stream.Finish();
            streamTokens.AddRange(stream.decoder.LiveTokens);
            var tail = Tail();
            // The last full-context word can be a guess about a clipped syllable.
            // Find an earlier shared word near the cut before joining the streams.
            for (int i = open.Count - 1; i >= 0 && open[i].End >= decodedAt - 25; i--)
            {
                if (open[i].Key.Length == 0) continue;
                int best = -1;
                long distance = 10;
                for (int j = parsed.Count - 1; j >= 0 && parsed[j].End >= open[i].End - 9; j--)
                {
                    long delta = Math.Abs(parsed[j].End - open[i].End);
                    if (delta >= distance || parsed[j].Key != open[i].Key || parsed[j].First < openStart) continue;
                    best = j;
                    distance = delta;
                }
                if (best < 0 || best + 1 == parsed.Count) continue;
                if (i < open.Count - 1 && parsed[^1].End < open[^1].End) break;
                open.RemoveRange(i, open.Count - i);
                for (int j = best; j < parsed.Count; j++) open.Add(parsed[j]);
                return;
            }
            open.AddRange(tail);
        }

        void Frame(int count)
        {
            audio.Append(partialFrame);
            pos++;
            bool changed = false;
            if (!skipStream)
            {
                double started = Now();
                stream.Push(partialFrame.AsSpan(0, count));
                if (!options.DecodeRtf.HasValue) streamSeconds += Math.Max(0, Now() - started);
                var tokens = stream.decoder.LiveTokens;
                if (tokens.Count > 0)
                {
                    streamTokens.AddRange(tokens);
                    tokens.Clear();
                    stream.decoder.DiscardLiveText();
                    changed = true;
                }
                if (pos >= 25 && streamSeconds * 25 > .55 * pos)
                {
                    skipStream = changed = true;
                    ClearTail();
                }
            }

            while (vadSamples + 512 <= pos * FrameSize)
            {
                int offset = (int)(vadSamples - origin * FrameSize);
                float p = detector.Probability(audio.Window.Slice(offset, 512));
                speaking = p > (speaking ? model.VadOff : model.VadOn);
                vadSamples += 512;
            }
            voiced.Add(speaking);
            quiet = speaking ? 0 : Math.Min(quiet + 1, 75);
            if (speaking)
            {
                changed |= unfinished;
                spoke = dirty = true;
                endTurn = unfinished = false;
            }
            else if (spoke)
            {
                if (model.HasTurnHead && quiet == 6 && !options.LowCpu)
                {
                    if (AssessTurn(false) is float p)
                    {
                        endTurn = p > .5f;
                        unfinished = !endTurn;
                        changed = true;
                    }
                }
                else if (model.HasTurnHead && quiet == 12)
                {
                    if (!endTurn && AssessTurn(false) is float p)
                    {
                        endTurn = p > .5f;
                        unfinished = !endTurn;
                    }
                    if (endTurn) EndSentence();
                    changed = true;
                }
                else if (quiet == (model.HasTurnHead ? 75 : 40))
                {
                    EndSentence();
                    changed = true;
                }
            }

            dirty |= streamTokens.Count > observedTokens;
            bool onset = speaking && voiced.LastIndexOf(false) >= Math.Max(0, voiced.Count - 5);
            long interval = pos - decodedAt;
            int minFrames = Math.Max(skipStream ? 0 : refresh, options.LowCpu ? 16 : 8);
            if (!closed && dirty && !onset && interval >= gap && (quiet >= 8 || interval >= minFrames))
            {
                Redecode(false);
                changed = true;
            }
            if (pos - openStart >= 625)
            {
                if (spoke || open.Count > 0) EndSentence();
                else { openStart = pos - 25; Trim(); }
                changed = true;
            }
            if (changed || shownOpen == null) Display();
        }

        float? AssessTurn(bool final)
        {
            if (!model.HasTurnHead) return null;
            int pad = final ? Math.Max(0, 6 - quiet) : 0;
            long from = Math.Max(Math.Max(origin, turnStart), pos - (options.LowCpu ? 250 : 750) + pad);
            var input = audio.Window[((int)(from - origin) * FrameSize)..];
            if (pad > 0)
            {
                var padded = new float[input.Length + pad * FrameSize];
                input.CopyTo(padded);
                input = padded;
            }
            var started = Now();
            var (_, probability) = model.TranscribeTurn(input);
            if (options.LowCpu) gap += 3 * FramesPerSecond * Elapsed(started, input.Length);
            if (probability is float p) events.Add(new LiveEvent.Eou(At(pos), p));
            return probability;
        }

        void Trim()
        {
            long keep = Math.Max(origin, openStart - 100);
            int frames = (int)(keep - origin);
            if (frames == 0) return;
            audio.Advance(frames * FrameSize);
            voiced.RemoveRange(0, frames);
            origin = keep;
            int remove = streamTokens.FindIndex(x => x.Frame >= keep);
            if (remove < 0) remove = streamTokens.Count;
            while (remove > 0 && remove < streamTokens.Count && !model.weights.Pieces[streamTokens[remove].Token].StartsWith('▁')) remove--;
            if (remove != 0)
            {
                streamTokens.RemoveRange(0, remove);
                InvalidateTail();
            }
            observedTokens = Math.Max(0, observedTokens - remove);
        }
    }
}
