// Adapted from dkaraush/tinyasr model.rs under Apache-2.0.
using TinyAsr.Audio;
using System.Runtime.InteropServices;
using System.Text;
using static System.MathF;

namespace TinyAsr;

public sealed partial class Recognizer : IDisposable
{
    readonly Weights weights;
    readonly int lang;
    readonly LogMel mel = new();
    bool disposed;
    public Recognizer(string modelPath, string language = "de", int threads = 1, ParallelFor? parallelFor = null)
        : this(new Weights(modelPath, threads) { HostParallelFor = parallelFor }, language) { }

    private Recognizer(Weights model, string language)
    {
        weights = model;
        string tag = language?.Trim().Replace('_', '-') ?? "";
        lang = Array.FindIndex(weights.Languages, s => s.Replace('_', '-').Equals(tag, StringComparison.OrdinalIgnoreCase));
        if (lang < 0 && tag.Length != 0)
            lang = Array.FindIndex(weights.Languages, s => s.Split('-', '_')[0].Equals(tag, StringComparison.OrdinalIgnoreCase));
        if (lang < 0) { weights.Dispose(); throw new ArgumentException($"Expected one of {string.Join(", ", weights.Languages)}.", nameof(language)); }
    }
    public IReadOnlyList<string> Languages => Array.AsReadOnly(weights.Languages);
    public bool HasTurnHead => weights.HasTurnHead;
    internal float VadOn => weights.VadOn;
    internal float VadOff => weights.VadOff;

    public (string Text, float? Probability) TranscribeTurn(ReadOnlySpan<float> pcm)
    {
        var text = Run(pcm, 1, out Decoder? decoder, assessTurn: true);
        return (text, decoder?.TurnProbability);
    }

    public string Transcribe(ReadOnlySpan<float> pcm, int beamWidth = 1) =>
        Run(pcm, beamWidth, out _);

    public string TranscribeWithPhrases(ReadOnlySpan<float> pcm, IEnumerable<string> phrases, int beamWidth = 4, float score = 1.3f) =>
        Run(pcm, beamWidth, out _, graph: ContextGraph.FromPhrases(weights.Pieces, weights.Allowed[lang], phrases, score));

    public string TranscribeWithContext(ReadOnlySpan<float> pcm, IEnumerable<(string Text, float Weight)> sources, int beamWidth = 4, float score = 1.3f) =>
        Run(pcm, beamWidth, out _, graph: ContextGraph.FromSources(weights.Pieces, weights.Allowed[lang], sources, score));

    public Word[] TranscribeWords(ReadOnlySpan<float> pcm, int beamWidth = 1)
    {
        Run(pcm, beamWidth, out Decoder? decoder);
        return decoder?.GetWords(pcm.Length) ?? [];
    }

    string Run(ReadOnlySpan<float> pcm, int beamWidth, out Decoder? decoder, bool assessTurn = false, ContextGraph? graph = null, LiveFeatures? cache = null)
    {
        decoder = null;
        ObjectDisposedException.ThrowIf(disposed, this);
        if (beamWidth is < 1 or > 16) throw new ArgumentOutOfRangeException(nameof(beamWidth));
        if (beamWidth == 1 && graph != null) throw new ArgumentException("Context biasing needs beam width >= 2.");
        int n = LogMel.FrameCount(pcm.Length);
        if (n < 16) return "";
        if (n > 3000) throw new ArgumentException("Use streaming for clips over 30 seconds.");
        weights.BeginPass(n);
        decoder = new Decoder(weights, lang);
        Tensor encoded;
        if (cache != null && !weights.IsZap)
            encoded = new Encoder(weights, lang, false).Encode(cache.Features(mel, pcm, n), cache);
        else
        {
            var features = weights.Rent(n * 80);
            for (int i = 0; i < n; i++) mel.Frame(pcm, i, features.AsSpan(i * 80));
            encoded = weights.IsZap ? new ZapEncoder(weights, lang).Encode(features, 0, 0)
                : new Encoder(weights, lang, false).Encode(features);
            weights.Return(features);
        }
        if (beamWidth > 1) return decoder.Search(encoded, beamWidth, graph, assessTurn);
        decoder.Decode(encoded, assessTurn);
        return decoder.Text;
    }

    public Session StartStream() => new(this);
    public void Dispose() { disposed = true; weights.Dispose(); }

    public sealed class Session
    {
        readonly Recognizer owner;
        internal readonly Encoder encoder;
        internal readonly Decoder decoder;
        readonly AudioRing audio = new(32000);
        static readonly float[] Silence = new float[16000];
        int start;
        long samples;
        public Word[] GetWords() => decoder.GetWords(samples);
        bool closed;
        readonly float[] features;
        readonly int step;
        readonly ZapEncoder? zap;
        readonly List<float> zapFrames = [];
        internal Session(Recognizer model)
        {
            ObjectDisposedException.ThrowIf(model.disposed, model);
            owner = model;
            model.weights.BeginPass();
            step = 2 * model.weights.Chunk;
            features = new float[(step + 13) * 80];
            if (model.weights.IsZap) zap = new(model.weights, model.lang);
            encoder = new(model.weights, model.lang, true);
            decoder = new(model.weights, model.lang);
        }
        public string Text => decoder.Text;
        public void Push(ReadOnlySpan<float> pcm)
        {
            ObjectDisposedException.ThrowIf(owner.disposed, owner);
            if (closed) throw new InvalidOperationException("Stream has finished.");
            samples += pcm.Length;
            while (!pcm.IsEmpty)
            {
                int count = Math.Min(16000, pcm.Length);
                audio.Append(pcm[..count]);
                pcm = pcm[count..];
                Process(false);
            }
        }
        void Process(bool final)
        {
            owner.weights.BeginPass();
            while (LogMel.FrameCount(audio.Count, final) >= start + step + 13)
            {
                var feat = features;
                for (int i = start == 0 ? 0 : 13; i < step + 13; i++) owner.mel.Frame(audio.Window, start + i, feat.AsSpan(i * 80));
                if (zap == null) decoder.Decode(encoder.Encode(feat));
                else ProcessZap();
                feat.AsSpan(step * 80).CopyTo(feat);
                audio.Advance((start + step - 1) * 160);
                start = 1;
            }
        }
        void ProcessZap()
        {
            var w = owner.weights;
            zapFrames.AddRange(features.AsSpan(zapFrames.Count == 0 ? 0 : 13 * 80));
            int max = (2 * w.Left + step + 13) * 80;
            if (zapFrames.Count > max) zapFrames.RemoveRange(0, zapFrames.Count - max);
            var all = zap!.Encode(zapFrames.ToArray(), w.Chunk, w.Left);
            int t = all.Length / 512;
            int take = Math.Min(w.Chunk / 2, t);
            int end = Math.Max(t - 2, take);
            if (take > 0) decoder.Decode(all[((end - take) * 512)..(end * 512)]);
            w.Return(all);
        }

        public string Finish()
        {
            if (!closed) { Push(Silence); samples -= 16000; Process(true); encoder.ReleaseHistory(); closed = true; }
            return Text;
        }
    }
}

internal sealed partial class Decoder
{
    readonly Weights w;
    readonly int lang;
    readonly StringBuilder text = new();
    readonly float[] h = new float[512], cell = new float[512];
    float[] pred = [];
    int skip, run, prev;
    readonly int[] context = new int[16];
    long frame;
    readonly List<(int Token, long Frame)> emissions = [];
    public string Text => text.ToString().Trim();
    public Decoder(Weights weights, int language)
    {
        w = weights; lang = language;
        Advance(0);
    }
    static float Sig(float a) => 1 / (1 + Exp(-a));
    float[] Recurrent(int id)
    {
        var v = w.InputGates(id);
        var u = w.Linear("decoder.lstm.weight_hh_l0", h);
        var b = w["decoder.lstm.bias_ih_l0"]; var c = w["decoder.lstm.bias_hh_l0"];
        for (int j = 0; j < u.Length; j++) u[j] = v[j] + (u[j] + (b[j] + c[j]));
        for (int j = 0; j < 512; j++)
        {
            cell[j] = Sig(u[j + 512]) * cell[j] + Sig(u[j]) * Tanh(u[j + 1024]);
            h[j] = Sig(u[j + 1536]) * Tanh(cell[j]);
        }
        w.Return(u);
        return w.Linear("decoder.lstm_proj", h);
    }

    void Advance(int id, float[]? capture = null)
    {
        if (w.IsZap)
        {
            Array.Copy(context, 1, context, 0, 15);
            context[15] = id;
            FinishAdvance(Convolution(), capture);
            return;
        }
        var emb = w["decoder.embedding.weight"];
        var y = w.HasLstm ? Recurrent(id) : w.Rent(512, true);
        var conv = w["decoder.conv.weight"];
        float gate = w.HasLstm ? w["decoder.lstm_gate_m.g"][0] : 0;
        for (int o = 0; o < 512; o++)
        {
            float s = 0;
            for (int j = 0; j < 4; j++)
            {
                int k = o / 4 * 4 + j;
                s += conv[o * 8 + j * 2] * emb[prev * 512 + k];
                s += conv[o * 8 + j * 2 + 1] * emb[id * 512 + k];
            }
            y[o] = Max(0, s) + gate * y[o];
        }
        prev = id;
        FinishAdvance(y, capture);
    }

    void FinishAdvance(float[] y, float[]? capture)
    {
        if (capture != null)
        {
            y.CopyTo(capture, 0);
            w.Return(y);
            return;
        }
        if (w.LanguageBias is { } bias)
            for (int j = 0; j < 512; j++) y[j] += bias[lang * 512 + j];
        w.Return(pred);
        pred = w.Linear("joiner.decoder_proj", y);
        w.Return(y);
    }
    public void Decode(Tensor enc, bool assessTurn = false)
    {
        var ep = w.Project("joiner.encoder_proj", enc);
        var joint = w.Rent(512);
        var allowed = w.Allowed[lang];
        bool tdt = w.HasDuration;
        int i = skip, t = ep.Length / 512;
        while (i < t)
        {
            for (int j = 0; j < 512; j++) joint[j] = Tanh(ep[i * 512 + j] + pred[j]);
            var scores = w.Linear("joiner.output_linear", joint, lang);

            int best = 0;
            for (int j = 1; j < scores.Length; j++)
                if (allowed[j] && scores[j] > scores[best]) best = j;
            int d = best == 0 ? 1 : 0;
            if (tdt)
            {
                var dur = w.Linear("joiner.duration_linear", joint);
                for (int j = d + 1; j < dur.Length; j++) if (dur[j] > dur[d]) d = j;
                w.Return(dur);
            }
            w.Return(scores);
            if (best != 0)
            {
                if (best != 12)
                {
                    emissions.Add((best, frame + i));
                    text.Append(w.Pieces[best].Replace('▁', ' '));
                }
                Advance(best);
            }
            run = d == 0 ? run + 1 : 0;
            if (run >= (tdt ? 5 : 3)) { d = 1; run = 0; }
            i += d;
        }
        w.Return(joint);
        w.Return(ep);
        if (assessTurn && w.HasTurnHead) TurnProbability = ScoreTurn(enc);
        w.Return(enc);
        frame += t;
        skip = i - t;
    }
}

public readonly record struct Segment(TimeSpan Start, TimeSpan End, string Text);
