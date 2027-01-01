using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

// Fixture reader for the pinned fr-de.tzf.gz only. Keeps the first unpadded encoder
// INT4 tensor per (N, K, G). No model loading, decoding or conversion is timed.
internal sealed class EncoderWeights
{
    private const string Sha256 = "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226";
    private readonly Dictionary<(int, int, int), (string Name, long Codes, long Scales, bool Half)> tensors = [];
    private readonly byte[] data;

    public EncoderWeights(string path)
    {
        using var file = File.OpenRead(path);
        if (!SHA256.HashData(file).AsSpan().SequenceEqual(Convert.FromHexString(Sha256)))
            throw new InvalidDataException($"Expected the fr-de.tzf.gz fixture with SHA-256 {Sha256}.");
        file.Position = 0;
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        using var raw = new MemoryStream();
        gzip.CopyTo(raw);
        data = raw.GetBuffer();
        raw.Position = 0;
        using var reader = new BinaryReader(raw);
        string ReadName() => Encoding.UTF8.GetString(reader.ReadBytes(reader.ReadUInt16()));
        void Align() => raw.Position = (raw.Position + 3) & ~3L;
        if (reader.ReadUInt32() != 0x35465a54) throw new InvalidDataException("Expected TZF5.");
        for (int i = reader.ReadInt32(); i > 0; i--) { ReadName(); reader.ReadInt32(); }
        for (int i = reader.ReadInt32(); i > 0; i--) { ReadName(); ReadName(); }
        for (int i = reader.ReadInt32(); i > 0; i--)
        {
            var name = ReadName();
            bool quantized = reader.ReadByte() == 1;
            var rank = reader.ReadByte();
            int rows = rank == 0 ? 1 : reader.ReadInt32(), cols = 1;
            for (var j = 1; j < rank; j++) cols *= reader.ReadInt32();
            if (!quantized)
            {
                Align();
                raw.Position += rows * cols * sizeof(float);
                continue;
            }
            int bits = reader.ReadByte(), group = reader.ReadInt32();
            bool half = reader.ReadByte() == 1;
            int groups = rows * ((cols + group - 1) / group);
            Align();
            var codes = raw.Position;
            raw.Position += (groups * group * bits + 7) / 8;
            Align();
            if (rank == 2 && bits == 4 && cols % group == 0 && name.StartsWith("encoder.", StringComparison.Ordinal))
                tensors.TryAdd((rows, cols, group), (name, codes, raw.Position, half));
            raw.Position += groups * (half ? 2 : 4);
        }
    }

    public string Fill(int n, int k, int g, Span<sbyte> codes, Span<float> scales)
    {
        if (!tensors.TryGetValue((n, k, g), out var t))
            throw new ArgumentException($"No INT4 weight matching N,K,G = {n},{k},{g}.");
        var packed = data.AsSpan((int)t.Codes, codes.Length / 2);
        for (int i = 0; i < packed.Length; i++)
        {
            codes[i * 2] = (sbyte)((packed[i] & 15) - 8);
            codes[i * 2 + 1] = (sbyte)((packed[i] >> 4) - 8);
        }
        var bytes = data.AsSpan((int)t.Scales);
        if (!t.Half) bytes[..(scales.Length * 4)].CopyTo(MemoryMarshal.AsBytes(scales));
        else
        {
            var values = MemoryMarshal.Cast<byte, Half>(bytes);
            for (int i = 0; i < scales.Length; i++) scales[i] = (float)values[i];
        }
        return t.Name;
    }
}
