// Adapted from dkaraush/tinyasr file.rs and session.rs, Apache-2.0.
using System.Runtime.InteropServices;
using System.Text;

namespace TinyAsr;

public sealed record RecordingPiece(TimeSpan Start, TimeSpan End, string Text, IReadOnlyList<Word> Words);

public sealed partial class Recognizer
{
    public TimeSpan ChunkDuration => TimeSpan.FromMilliseconds(weights.Chunk * 20);

    /// <summary>Full-context decoding of prerecorded speech, with the original greedy default.</summary>
    public IEnumerable<Segment> TranscribeRecording(ReadOnlyMemory<float> samples, SpeechDetector detector,
        int beamWidth = 1, CancellationToken cancellationToken = default)
    {
        foreach (var piece in TranscribeRecordingWords(samples, detector, beamWidth, cancellationToken: cancellationToken))
            yield return new Segment(piece.Start, piece.End, piece.Text);
    }

    /// <summary>Yield words with absolute times, keeping only a bounded window of audio.</summary>
    public IEnumerable<RecordingPiece> TranscribeRecordingWords(ReadOnlyMemory<float> samples, SpeechDetector detector,
        int beamWidth = 4, ParagraphModel? paragraphs = null, CancellationToken cancellationToken = default)
    {
        using var recording = StartRecording(detector, beamWidth, paragraphs);
        while (!samples.IsEmpty)
        {
            int n = Math.Min(16000, samples.Length);
            foreach (var piece in recording.Push(samples.Span[..n], cancellationToken)) yield return piece;
            samples = samples[n..];
        }
        foreach (var piece in recording.Finish(cancellationToken)) yield return piece;
    }

    public Recording StartRecording(SpeechDetector detector, int beamWidth = 4, ParagraphModel? paragraphs = null) =>
        new(this, detector, beamWidth, paragraphs);

    public sealed partial class Recording : IDisposable
    {
        const int Frame = 640, Cap = 500, Pad = 6, Tail = 20, Lookahead = 25;
        readonly Recognizer owner;
        readonly SpeechDetector detector;
        readonly int beam;
        readonly Writing writing;
        readonly ParagraphModel.Session? formatter;
        readonly Queue<RecordingPiece> pending = [];
        readonly List<float> audio = [];
        readonly List<bool> voiced = [];
        ContextGraph? graph;
        int open, context, vadDone, tried;
        long total, baseFrame, lastEnd;
        bool inSpeech, finished, disposed, ended = true;

        internal Recording(Recognizer owner, SpeechDetector detector, int beam, ParagraphModel? paragraphs)
        {
            ArgumentNullException.ThrowIfNull(detector);
            ArgumentOutOfRangeException.ThrowIfLessThan(beam, 1);
            ArgumentOutOfRangeException.ThrowIfGreaterThan(beam, 16);
            ObjectDisposedException.ThrowIf(owner.disposed, owner);
            this.owner = owner;
            this.detector = detector;
            this.beam = beam;
            writing = Writing.For(owner.weights, owner.lang);
            formatter = paragraphs?.StartStream(owner.Language);
            detector.Reset();
        }

        public string Language => owner.Language;
        public TimeSpan Duration => TimeSpan.FromTicks(total * 625);
        public TimeSpan Position => TimeSpan.FromTicks(Math.Min(total, (baseFrame + open) * Frame) * 625);
        public int BufferedSamples => audio.Count;

        public void SetContextPhrases(IEnumerable<string> phrases, float score = 1.3f)
        {
            CheckBeam();
            graph = ContextGraph.FromPhrases(owner.weights.Pieces, owner.weights.Allowed[owner.lang], phrases, score);
        }

        public void SetContext(IEnumerable<(string Text, float Weight)> sources, float score = 1.3f)
        {
            CheckBeam();
            graph = ContextGraph.FromSources(owner.weights.Pieces, owner.weights.Allowed[owner.lang], sources, score);
        }

        void CheckBeam()
        {
            ObjectDisposedException.ThrowIf(disposed || owner.disposed, this);
            if (beam == 1) throw new InvalidOperationException("Context biasing needs beam width >= 2.");
        }

        public IReadOnlyList<RecordingPiece> Push(ReadOnlySpan<float> pcm, CancellationToken cancellationToken = default)
        {
            ObjectDisposedException.ThrowIf(disposed || owner.disposed, this);
            if (finished || pcm.IsEmpty) return [];
            List<RecordingPiece> result = [];
            while (!pcm.IsEmpty)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int n = Math.Min(16000, pcm.Length);
                audio.AddRange(pcm[..n]);
                total += n;
                pcm = pcm[n..];
                if (audio.Count / Frame > voiced.Count) Process(result, false, cancellationToken);
            }
            return result;
        }

        public IReadOnlyList<RecordingPiece> Finish(CancellationToken cancellationToken = default)
        {
            ObjectDisposedException.ThrowIf(disposed || owner.disposed, this);
            if (finished) return [];
            cancellationToken.ThrowIfCancellationRequested();
            List<RecordingPiece> result = [];
            int remainder = audio.Count % Frame;
            if (remainder != 0) audio.AddRange(new float[Frame - remainder]);
            Process(result, true, cancellationToken);
            Flush(result, true);
            baseFrame += voiced.Count;
            open = 0;
            finished = true;
            Clear();
            return result;
        }

        public void Dispose()
        {
            if (disposed) return;
            if (!finished) Clear();
            disposed = true;
        }

        void Clear()
        {
            audio.Clear();
            voiced.Clear();
            pending.Clear();
            detector.Reset();
        }

        void Process(List<RecordingPiece> result, bool final, CancellationToken token)
        {
            var pcm = CollectionsMarshal.AsSpan(audio);
            while (voiced.Count < pcm.Length / Frame)
            {
                token.ThrowIfCancellationRequested();
                while (vadDone + 512 <= (voiced.Count + 1) * Frame)
                {
                    float probability = detector.Probability(pcm.Slice(vadDone, 512));
                    inSpeech = probability > (inSpeech ? owner.VadOff : owner.VadOn);
                    vadDone += 512;
                }
                voiced.Add(inSpeech);
            }
            while (open < voiced.Count)
            {
                token.ThrowIfCancellationRequested();
                int first = voiced.IndexOf(true, open);
                if (first < 0)
                {
                    // Preserve up to a second of onset context even for packetized input.
                    open = Math.Max(open, voiced.Count - Lookahead);
                    break;
                }
                if (!TryDecode(first, final, token, out var piece)) break;
                if (piece == null) continue;
                if (formatter == null) result.Add(piece);
                else
                {
                    pending.Enqueue(piece);
                    Flush(result, false);
                }
            }

            // Preserve four seconds of left context and unfinished 512-sample VAD blocks.
            int drop = Math.Min(open - 100, vadDone / Frame);
            if (drop < Lookahead) return;
            audio.RemoveRange(0, drop * Frame);
            voiced.RemoveRange(0, drop);
            baseFrame += drop;
            open -= drop;
            tried = Math.Max(0, tried - drop);
            vadDone -= drop * Frame;
        }

        (float[] Samples, int[] Map) Compress(int start, int end, int tail)
        {
            var map = new List<int>(end - start);
            bool lead = true;
            for (int i = start; i < end;)
            {
                if (voiced[i]) { lead = false; map.Add(i++); continue; }
                int j = i;
                while (j < end && !voiced[j]) j++;
                for (int k = i; k < j; k++)
                    if (lead ? j - k <= 25 : k - i < 20 || j - k <= 20) map.Add(k);
                i = j;
            }
            var samples = new float[(map.Count + tail) * Frame];
            var source = CollectionsMarshal.AsSpan(audio);
            for (int i = 0; i < map.Count; i++)
                source.Slice(map[i] * Frame, Frame).CopyTo(samples.AsSpan(i * Frame));
            return (samples, map.ToArray());
        }

        bool TryDecode(int first, bool final, CancellationToken token, out RecordingPiece? piece)
        {
            piece = null;
            int n = voiced.Count, cap = first + Cap, b = first, quiet = 0;
            int[] map = [];
            Decoder? decoder = null;
            int heard = -1;
            bool end = false;
            var samples = CollectionsMarshal.AsSpan(audio);
            while (b < n && b < cap && quiet < 75)
            {
                quiet = voiced[b++] ? 0 : quiet + 1;
                if (quiet != Pad || !owner.HasTurnHead || b <= tried) continue;
                if (!final && b + Pad + Lookahead > n) return false;
                if (voiced.IndexOf(true, b, Math.Min(Pad, n - b)) >= 0) continue;
                token.ThrowIfCancellationRequested();
                tried = b;
                if (context == 0)
                {
                    var input = Compress(open, b, 0);
                    owner.Run(input.Samples, beam, out var attempt, assessTurn: true, graph: graph);
                    if (attempt?.TurnProbability is not > .5f) continue;
                    decoder = attempt;
                    map = input.Map;
                    heard = b;
                }
                else
                {
                    int from = Math.Max(open, b - 750);
                    if (owner.TranscribeTurn(samples[(from * Frame)..(b * Frame)]).Probability is not > .5f) continue;
                }
                b = Math.Min(n, b + Pad);
                end = true;
                break;
            }
            end |= quiet >= 75;
            if (!final && ((!end && b < cap) || b + Lookahead > n)) return false;
            bool capped = !end && b >= cap && (b < n || !final);
            if (decoder == null)
            {
                var input = Compress(Math.Max(0, open - context), b, Tail);
                owner.Run(input.Samples, beam, out decoder, graph: graph);
                map = input.Map;
            }
            var tokens = decoder?.RecordingTokens(map) ?? [];
            var words = Group(tokens);
            int next = b;
            context = 0;
            if (capped && words.Count >= 2)
            {
                int index = words.FindLastIndex(words.Count - 2, word => writing.IsEnd(word.Text));
                context = index >= 0 ? 25 : 100;
                if (index < 0)
                {
                    int gap = 0;
                    index = words.Count - 2;
                    for (int j = 0; j < words.Count - 1; j++)
                        if (words[j + 1].Start - words[j].End > gap)
                        {
                            gap = words[j + 1].Start - words[j].End;
                            index = j;
                        }
                }
                next = Math.Max(open + 1, (words[index].End + words[index + 1].Start + 1) / 2);
                words.RemoveRange(index + 1, words.Count - index - 1);
            }
            if (words.Count != 0)
            {
                bool? close = end ? true : null;
                string last = words[^1].Text;
                if (!end && !capped && final && owner.HasTurnHead && Language != "km" &&
                    (!writing.IsEnd(last) || last.EndsWith(writing.Stop, StringComparison.Ordinal) && !last.EndsWith("...", StringComparison.Ordinal)))
                {
                    int from = Math.Max(open, b - 750);
                    var turn = new float[(b - from + Math.Max(0, Pad - quiet)) * Frame];
                    samples[(from * Frame)..(b * Frame)].CopyTo(turn);
                    if (owner.TranscribeTurn(turn).Probability is float p) close = p > .5f;
                }
                piece = Render(tokens, words, close, heard);
            }
            open = next;
            tried = 0;
            return true;
        }
    }
}

internal sealed partial class Decoder
{
    internal List<(int Token, long Frame)> RecordingTokens(int[] map)
    {
        List<(int Token, long Frame)> result = [];
        if (map.Length > 0)
            foreach (var (id, frame) in emissions)
                if (id != 12) result.Add((id, map[(int)Math.Min(frame, map.Length - 1)]));
        return result;
    }
}
