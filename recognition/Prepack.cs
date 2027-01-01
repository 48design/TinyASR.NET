using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using TinyAsr.Int4;

namespace TinyAsr;

public sealed partial class Recognizer
{
    /// <summary>True when the native CPU layouts were restored from a validated cache.</summary>
    public bool LoadedFromCache => weights.LoadedFromCache;

    /// <summary>Reuse prepacked CPU weights in an application-private directory. The source remains required.</summary>
    public static Recognizer OpenCached(string modelPath, string cacheDirectory, string language = "de",
        int threads = 1, ParallelFor? parallelFor = null)
    {
        var model = Weights.OpenCached(modelPath, cacheDirectory, threads, null);
        model.HostParallelFor = parallelFor;
        return new(model, language);
    }

    /// <summary>Use cached CPU weights with thread tuning. Explicit accelerators need the original weight codes.</summary>
    public static Recognizer OpenCached(string modelPath, string cacheDirectory, string language, HardwareOptions hardware)
    {
        ArgumentNullException.ThrowIfNull(hardware);
        if (hardware.Accelerator != null) return new(modelPath, language, hardware);
        var model = Weights.OpenCached(modelPath, cacheDirectory, hardware.MaxThreads, hardware);
        try { model.Tune(); return new(model, language); }
        catch { model.Dispose(); throw; }
    }
}

internal sealed partial class Weights
{
    // Bump when tensor packing, layout selection or normalization changes.
    const int CacheVersion = 1;
    const int DigestBytes = SHA256.HashSizeInBytes;
    static int Layout => (FloatPanels.IsSupported ? 1 : 0) | (Avx2.IsSupported ? 2 : 0)
        | (AvxVnni.V512.IsSupported ? 4 : 0) | (Avx512BW.IsSupported ? 8 : 0);

    internal bool LoadedFromCache { get; private set; }

    internal static Weights OpenCached(string path, string directory, int threads, HardwareOptions? hardware)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        if (!BitConverter.IsLittleEndian) return new(path, threads, hardware);
        using var source = File.OpenRead(path);
        byte[] digest = SHA256.HashData(source);
        string file = Path.Combine(directory, $"tinyasr-v{CacheVersion}-{Layout:x}-{Convert.ToHexStringLower(digest)}.pack");
        var model = new Weights(threads, hardware);
        if (File.Exists(file))
        {
            try
            {
                model.ReadCache(file, digest);
                model.LoadedFromCache = true;
                return model;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException
                or ArgumentException or FormatException or OverflowException or KeyNotFoundException or NotSupportedException)
            {
                model.Dispose();
                model = new Weights(threads, hardware);
            }
        }
        source.Position = 0;
        model.LoadTzf(source, path, false);
        try { model.WriteCache(file, digest); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or NotSupportedException)
        {
            // The cache is optional. Read-only installations can still recognize speech.
        }
        return model;
    }

    enum Kind : byte { Plain, FloatPanel, Int8, Int4 }

    void WriteCache(string path, byte[] digest)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = new FileStream(temp, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 65536))
            {
                using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
                void Name(string value)
                {
                    int length = Encoding.UTF8.GetByteCount(value);
                    if (length > ushort.MaxValue) throw new IOException("Cache entry too long.");
                    Span<byte> data = length <= 256 ? stackalloc byte[length] : new byte[length];
                    writer.Write((ushort)length);
                    Encoding.UTF8.GetBytes(value, data);
                    writer.Write(data);
                }
                stream.Position = DigestBytes;
                writer.Write("TASR"u8);
                writer.Write(CacheVersion);
                writer.Write(Layout);
                writer.Write(digest);
                writer.Write(Config.Count);
                foreach (var (key, value) in Config) { Name(key); writer.Write(value); }
                writer.Write(Text.Count);
                foreach (var (key, value) in Text) { Name(key); Name(value); }
                writer.Write(shapes.Count);
                foreach (var (key, shape) in shapes)
                {
                    Name(key);
                    writer.Write(shape.Rows);
                    writer.Write(shape.Width);
                    if (packed.TryGetValue(key, out var matrix))
                    {
                        writer.Write((byte)Kind.Int4);
                        matrix.WritePacked(stream);
                    }
                    else if (int8.TryGetValue(key, out var quantized))
                    {
                        writer.Write((byte)Kind.Int8);
                        quantized.WritePacked(stream);
                    }
                    else if (panels.TryGetValue(key, out var tiled))
                    {
                        writer.Write((byte)Kind.FloatPanel);
                        tiled.WritePacked(stream);
                    }
                    else
                    {
                        writer.Write((byte)Kind.Plain);
                        stream.Write(MemoryMarshal.AsBytes(values[key].AsSpan()));
                    }
                }
                writer.Write(Pieces.Length);
                foreach (var token in Pieces) Name(token);
                writer.Flush();
                stream.Position = DigestBytes;
                var hash = SHA256.HashData(stream);
                stream.Position = 0;
                stream.Write(hash);
            }
            File.Move(temp, path, overwrite: true);
        }
        finally { File.Delete(temp); }
    }

    void ReadCache(string path, byte[] sourceDigest)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 65536);
        Span<byte> digest = stackalloc byte[DigestBytes];
        file.ReadExactly(digest);
        if (!digest.SequenceEqual(SHA256.HashData(file))) throw new InvalidDataException("Cache checksum mismatch.");
        file.Position = DigestBytes;
        using var reader = new BinaryReader(file);
        if (!reader.ReadBytes(4).AsSpan().SequenceEqual("TASR"u8) || reader.ReadInt32() != CacheVersion ||
            reader.ReadInt32() != Layout || !reader.ReadBytes(DigestBytes).AsSpan().SequenceEqual(sourceDigest))
            throw new InvalidDataException("Wrong model or CPU layout.");
        string Name() => ReadName(file, reader.ReadUInt16());
        int Count(int maximum)
        {
            int value = reader.ReadInt32();
            return (uint)value <= maximum ? value : throw new InvalidDataException("Invalid count.");
        }
        for (int i = Count(4096); i > 0; i--) Config.Add(Name(), reader.ReadInt32());
        for (int i = Count(4096); i > 0; i--) Text.Add(Name(), Name());
        ValidateConfig();
        for (int i = Count(20000); i > 0; i--)
        {
            string key = Name();
            int n = Count(65536), k = Count(32_000_000);
            if (n == 0 || k == 0 || (long)n * k > 32_000_000) throw new InvalidDataException("Invalid tensor shape.");
            shapes.Add(key, (n, k));
            switch ((Kind)reader.ReadByte())
            {
                case Kind.Int4 when k % 64 == 0:
                    packed.Add(key, Int4Matrix.ReadPacked(file, n, k));
                    if (!buffers.ContainsKey(k)) buffers.Add(k, new(k, 64));
                    break;
                case Kind.Int8:
                    var data = GC.AllocateUninitializedArray<byte>(n * k);
                    file.ReadExactly(data);
                    int8.Add(key, new(data, ReadFloats(file, n), k, prepacked: true));
                    break;
                case Kind.FloatPanel when FloatPanels.IsSupported:
                    panels.Add(key, new(ReadFloats(file, n * k), n, k, prepacked: true));
                    break;
                case Kind.Plain:
                    values.Add(key, ReadFloats(file, n * k));
                    break;
                default: throw new InvalidDataException("Invalid tensor layout.");
            }
        }
        Pieces = new string[Count(65536)];
        if (Pieces.Length == 0) throw new InvalidDataException("Missing vocabulary.");
        for (int i = 0; i < Pieces.Length; i++) Pieces[i] = Name();
        if (file.Position != file.Length) throw new InvalidDataException("Unexpected cache data.");
        ConfigureLanguages();
    }
}
