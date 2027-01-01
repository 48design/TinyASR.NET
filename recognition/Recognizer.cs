// Adapted from dkaraush/tinyasr model.rs under Apache-2.0.
using TinyAsr.Audio;
using System.Runtime.InteropServices;
using System.Text;
using static System.MathF;

namespace TinyAsr;

public sealed class Recognizer : IDisposable
{
    readonly Weights weights;
    readonly int lang;
    readonly LogMel mel = new();
    bool disposed;
    public Recognizer(string modelPath, string language = "de")
    {
        weights = new(modelPath);
        lang = Array.FindIndex(new[] { weights.Text["lang.0"], weights.Text["lang.1"] }, s => s == language);
        if (lang < 0) { weights.Dispose(); throw new ArgumentException("Expected de or fr.", nameof(language)); }
    }
    public string Transcribe(ReadOnlySpan<float> pcm, int beamWidth = 1) =>
        Run(pcm, beamWidth, out _);

    public Word[] TranscribeWords(ReadOnlySpan<float> pcm)
    {
        Run(pcm, 1, out Decoder? decoder);
        return decoder?.GetWords(pcm.Length) ?? [];
    }

    string Run(ReadOnlySpan<float> pcm, int beamWidth, out Decoder? decoder)
    {
        decoder = null;
        ObjectDisposedException.ThrowIf(disposed, this);
        if (beamWidth is < 1 or > 16) throw new ArgumentOutOfRangeException(nameof(beamWidth));
        int n = LogMel.FrameCount(pcm.Length);
        if (n < 16) return "";
        if (n > 3000) throw new ArgumentException("Use streaming for clips over 30 seconds.");
        weights.BeginPass(n);
        var features = new float[n * 80];
        for (int i = 0; i < n; i++) mel.Frame(pcm, i, features.AsSpan(i * 80));
        decoder = new Decoder(weights, lang);
        var encoded = new Encoder(weights, lang, false).Encode(features);
        if (beamWidth > 1) return decoder.Search(encoded, beamWidth);
        decoder.Decode(encoded);
        return decoder.Text;
    }

    public Session StartStream() => new(this);
    public void Dispose() { disposed = true; weights.Dispose(); }

    public sealed class Session
    {
        readonly Recognizer owner;
        readonly Encoder encoder;
        readonly Decoder decoder;
        readonly List<float> audio = [];
        int start;
        long samples;
        public Word[] GetWords() => decoder.GetWords(samples);
        bool closed;
        readonly float[] features = new float[77 * 80];
        internal Session(Recognizer model)
        {
            ObjectDisposedException.ThrowIf(model.disposed, model);
            owner = model;
            model.weights.BeginPass();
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
                audio.AddRange(pcm[..count]);
                pcm = pcm[count..];
                Process(false);
            }
        }
        void Process(bool final)
        {
            owner.weights.BeginPass();
            while (LogMel.FrameCount(audio.Count, final) >= start + 77)
            {
                var feat = features;
                for (int i = start == 0 ? 0 : 13; i < 77; i++) owner.mel.Frame(CollectionsMarshal.AsSpan(audio), start + i, feat.AsSpan(i * 80));
                decoder.Decode(encoder.Encode(feat));
                feat.AsSpan(64 * 80).CopyTo(feat);
                audio.RemoveRange(0, (start + 63) * 160);
                start = 1;
            }
        }
        public string Finish()
        {
            if (!closed) { Push(new float[16000]); samples -= 16000; Process(true); closed = true; }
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
    long frame;
    readonly List<(int Token, long Frame)> emissions = [];
    public string Text => text.ToString().Trim();
    public Decoder(Weights weights, int language)
    {
        w = weights; lang = language;
        Advance(0);
    }
    static float Sig(float a) => 1 / (1 + Exp(-a));
    void Advance(int id)
    {
        var emb = w["decoder.embedding.weight"];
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
        var y = w.Linear("decoder.lstm_proj", h);
        var conv = w["decoder.conv.weight"];
        float gate = w["decoder.lstm_gate_m.g"][0];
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
        w.Return(pred);
        pred = w.Linear("joiner.decoder_proj", y);
        w.Return(y);
    }
    public void Decode(float[] enc)
    {
        var ep = w.Linear("joiner.encoder_proj", enc);
        var joint = w.Rent(512);
        int i = skip, t = ep.Length / 512;
        while (i < t)
        {
            for (int j = 0; j < 512; j++) joint[j] = Tanh(ep[i * 512 + j] + pred[j]);
            var scores = w.Linear("joiner.output_linear", joint, lang);
            var dur = w.Linear("joiner.duration_linear", joint);
            int best = 0;
            for (int j = 1; j < scores.Length; j++)
                if ((j < 32 || (j - 32) / 1024 == lang) && scores[j] > scores[best]) best = j;
            int d = best == 0 ? 1 : 0;
            for (int j = d + 1; j < dur.Length; j++) if (dur[j] > dur[d]) d = j;
            w.Return(scores);
            w.Return(dur);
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
            if (run >= 5) { d = 1; run = 0; }
            i += d;
        }
        w.Return(joint);
        w.Return(ep);
        w.Return(enc);
        frame += t;
        skip = i - t;
    }
}

public readonly record struct Segment(TimeSpan Start, TimeSpan End, string Text);
