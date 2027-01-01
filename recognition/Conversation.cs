using System.Runtime.InteropServices;

namespace TinyAsr;

/// <summary>Speech-gated live decoding with a full-context pass at each endpoint.</summary>
public sealed class Conversation
{
    readonly Recognizer model;
    readonly SpeechDetector detector;
    readonly int beam;
    Recognizer.Session? session;
    readonly List<float> audio = [];
    readonly float[] block = new float[512];
    int filled, quiet;
    long samples;
    bool closed;

    public Conversation(Recognizer recognizer, string sileroPath, int beamWidth = 1)
    {
        if (beamWidth is < 1 or > 16) throw new ArgumentOutOfRangeException(nameof(beamWidth));
        model = recognizer;
        beam = beamWidth;
        detector = new(sileroPath);
    }
    public string Partial => session?.Text ?? "";

    public IReadOnlyList<Segment> Push(ReadOnlySpan<float> pcm)
    {
        if (closed) throw new InvalidOperationException("Conversation has finished.");
        List<Segment>? commits = null;
        while (!pcm.IsEmpty)
        {
            int count = Math.Min(512 - filled, pcm.Length);
            pcm[..count].CopyTo(block.AsSpan(filled));
            pcm = pcm[count..]; filled += count;
            if (filled < 512) break;
            filled = 0;
            samples += 512;
            float p = detector.Probability(block);
            audio.AddRange(block.AsSpan());
            if (session == null)
            {
                if (p < model.VadOn)
                {
                    if (audio.Count > 5120) audio.RemoveRange(0, 512);
                    continue;
                }
                session = model.StartStream();
                session.Push(CollectionsMarshal.AsSpan(audio));
            }
            else session.Push(block);
            quiet = p <= model.VadOff ? quiet + 1 : 0;
            if (audio.Count >= 320000 || quiet >= (model.HasTurnHead ? 94 : 16))
                Commit(commits ??= []);
            else if (model.HasTurnHead && quiet >= 8 && (quiet - 8) % 15 == 0)
            {
                var (text, probability) = model.TranscribeTurn(CollectionsMarshal.AsSpan(audio));
                if (probability > .5f) Commit(commits ??= [], beam == 1 ? text : null);
            }
        }
        return commits ?? (IReadOnlyList<Segment>)Array.Empty<Segment>();
    }

    void Commit(List<Segment> result, string? greedy = null)
    {
        string text = greedy ?? model.Transcribe(CollectionsMarshal.AsSpan(audio), beam);
        if (text.Length > 0) result.Add(new(TimeSpan.FromSeconds((samples - audio.Count) / 16000d), TimeSpan.FromSeconds(samples / 16000d), text));
        session = null; quiet = 0; audio.Clear();
    }

    public IReadOnlyList<Segment> Finish()
    {
        List<Segment> result = [];
        if (closed) return result;
        closed = true;
        if (session != null)
        {
            audio.AddRange(block.AsSpan(0, filled));
            samples += filled;
            Commit(result);
        }
        return result;
    }
}
