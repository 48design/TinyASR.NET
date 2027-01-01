using System.Buffers.Binary;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Concentus;
using Snappier;

namespace TinyAsr.Benchmark;

internal static class Inputs
{
    const string Models = "https://raw.githubusercontent.com/dkaraush/tinyasr/caecfc07cc1ebc5cc13337642ae7641c56455a6d/models/";
    const string Dataset = "https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/9db1547a214167d129e6ce11f43f3d52fc707d6d/german/test/0000.parquet";
    const int PrefixLength = 47_263_820;
    const string PrefixHash = "9c4e7835dfb9bf7dc41f1e72800b099dc5462433f7e4f377c764058295c42f8e";
    static readonly HttpClient Client = new() { Timeout = Timeout.InfiniteTimeSpan };

    internal static async Task<(string Model, string Vad, (string Id, string Path, string Reference)[] Clips)> PrepareAsync(
        string cacheDirectory, Action<string> log, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        cacheDirectory = Directory.CreateDirectory(cacheDirectory).FullName;
        var model = await ModelAsync("fr-de.tzf", 32_274_593, "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
            37_013_290, "18d414e8063fc51930fde88790432d1072043f8a23962c494371471d3cdbb4dc");
        var vad = await ModelAsync("silero_vad.onnx", 1_936_861, "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
            2_204_103, "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31");

        string source = Path.Combine(cacheDirectory, "mls-de-9db1547a.prefix");
        if (!await ValidAsync(source, PrefixLength, PrefixHash, token))
            await DownloadAsync(Dataset, source, PrefixLength, PrefixHash, true, log, token);

        var results = new List<(string, string, string)>(12);
        OpusCodecFactory.AttemptToUseNativeLibrary = false;
        using var stream = File.OpenRead(source);
        foreach (var group in Groups)
        {
            token.ThrowIfCancellationRequested();
            var audio = ReadPage(stream, group.Audio);
            var text = ReadPage(stream, group.Text);
            foreach (var (row, id, samples) in group.Rows)
            {
                token.ThrowIfCancellationRequested();
                log($"Sprachaufnahme {results.Count + 1}/12 dekodieren  {id}");
                string path = Path.Combine(cacheDirectory, id + ".pcm");
                var pcm = Decode(Value(audio, row), samples);
                WritePcm(path, pcm);
                results.Add((id, path, Encoding.UTF8.GetString(Value(text, row))));
            }
        }
        return (model, vad, results.ToArray());

        async Task<string> ModelAsync(string name, int compressedLength, string compressedHash, int length, string hash)
        {
            string path = Path.Combine(cacheDirectory, name);
            if (await ValidAsync(path, length, hash, token)) return path;
            string temporary = Temporary(path);
            try
            {
                await DownloadAsync(Models + name + ".gz", temporary + ".gz", compressedLength, compressedHash, false, log, token);
                using (var input = File.OpenRead(temporary + ".gz"))
                using (var gzip = new GZipStream(input, CompressionMode.Decompress))
                await using (var output = File.Create(temporary))
                    await gzip.CopyToAsync(output, token);
                if (!await ValidAsync(temporary, length, hash, token))
                    throw new InvalidDataException($"Ungültige entpackte Modelldatei {name}.");
                File.Move(temporary, path, true);
            }
            finally
            {
                File.Delete(temporary);
                File.Delete(temporary + ".gz");
            }
            return path;
        }
    }

    static string Temporary(string path) => path + "." + Guid.NewGuid().ToString("N") + ".tmp";

    static async Task<bool> ValidAsync(string path, int length, string hash, CancellationToken token)
    {
        if (!File.Exists(path) || new FileInfo(path).Length != length) return false;
        using var file = File.OpenRead(path);
        return Convert.ToHexStringLower(await SHA256.HashDataAsync(file, token)) == hash;
    }

    static async Task DownloadAsync(string url, string path, int length, string hash, bool prefix, Action<string> log, CancellationToken token)
    {
        string temporary = Temporary(path);
        string label = prefix ? "MLS Deutsch" : Path.GetFileName(url);
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                log($"Download von {label}  {length / 1048576d:F1} MiB");
                using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
                timeout.CancelAfter(TimeSpan.FromMinutes(10));
                using var request = new HttpRequestMessage(HttpMethod.Get, url);
                if (prefix) request.Headers.Range = new RangeHeaderValue(0, length - 1);
                using var response = await Client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, timeout.Token);
                response.EnsureSuccessStatusCode();
                if (response.StatusCode == HttpStatusCode.PartialContent && response.Content.Headers.ContentRange?.From != 0)
                    throw new InvalidDataException("Der Server hat den falschen Dateibereich geliefert.");
                using var data = await response.Content.ReadAsStreamAsync(timeout.Token);
                await using (var output = File.Create(temporary))
                {
                    byte[] buffer = new byte[65536];
                    for (int written = 0, progress = 0; written < length;)
                    {
                        int n = await data.ReadAsync(buffer.AsMemory(0, Math.Min(buffer.Length, length - written)), timeout.Token);
                        if (n == 0) throw new EndOfStreamException($"Unvollständiger Download von {label}.");
                        await output.WriteAsync(buffer.AsMemory(0, n), timeout.Token);
                        written += n;
                        if (written * 10 / length > progress)
                        {
                            progress = written * 10 / length;
                            log($"{label}  {progress * 10}%");
                        }
                    }
                }
                if (!await ValidAsync(temporary, length, hash, token)) throw new InvalidDataException($"SHA-256-Prüfsumme für {label} stimmt nicht überein.");
                File.Move(temporary, path, true);
                return;
            }
            catch (Exception e) when (attempt < 3 && !token.IsCancellationRequested &&
                e is HttpRequestException or EndOfStreamException or OperationCanceledException)
            {
                log($"Erneuter Downloadversuch für {label} ({e.Message})");
                await Task.Delay(TimeSpan.FromSeconds(attempt), token);
            }
            catch (OperationCanceledException e) when (!token.IsCancellationRequested)
            {
                throw new TimeoutException($"Zeitüberschreitung beim Download von {label}.", e);
            }
            finally { File.Delete(temporary); }
        }
    }

    // Snappy dictionary payloads and row indices in the SHA-256-pinned Parquet prefix only.
    // These pages contain distinct non-null values in row order, length-prefixed in little endian.
    readonly record struct Group(Range Audio, Range Text, (int Row, string Id, int Samples)[] Rows);
    static readonly Group[] Groups =
    [
        new(25..6241752, 6245149..6256055, [(0, "4705_13109_000000", 287520), (1, "4705_13109_000001", 229600),
            (2, "4705_13109_000002", 263360), (3, "4705_13109_000003", 170400), (38, "1054_1599_000000", 310080)]),
        new(6259823..13979624, 13982992..13996689, [(20, "2252_1599_000000", 320000)]),
        new(14000374..20765395, 20768881..20781305, [(17, "1844_1599_000000", 168960), (39, "3588_1614_000000", 218400)]),
        new(20785071..27449658, 27453149..27466670, [(56, "3052_2124_000000", 306080)]),
        new(27470852..34139528, 34142959..34158627, [(48, "3363_2124_000000", 190560)]),
        new(34162883..40577178, 40580713..40596562, [(68, "3040_2130_000000", 266400)]),
        new(40600591..47245253, 47248773..PrefixLength, [(27, "278_2431_000000", 269440)])
    ];

    static byte[] ReadPage(FileStream source, Range range)
    {
        var (start, length) = range.GetOffsetAndLength(PrefixLength);
        source.Position = start;
        byte[] page = GC.AllocateUninitializedArray<byte>(length);
        source.ReadExactly(page);
        return Snappy.DecompressToArray(page);
    }

    static ReadOnlySpan<byte> Value(ReadOnlySpan<byte> page, int row)
    {
        while (true)
        {
            int length = BinaryPrimitives.ReadInt32LittleEndian(page);
            if (row-- == 0) return page.Slice(4, length);
            page = page[(length + 4)..];
        }
    }

    static float[] Decode(ReadOnlySpan<byte> ogg, int samples)
    {
        using var decoder = OpusCodecFactory.CreateDecoder(16000, 1);
        Span<byte> packet = stackalloc byte[2048];
        float[] decoded = new float[samples + 1920 + 104];
        int bytes = 0, count = 0, frames = 0, skip = 0;
        long granule = 0;
        while (!ogg.IsEmpty)
        {
            if (!ogg.StartsWith("OggS"u8)) throw new InvalidDataException("Ungültiger Ogg-Datenblock.");
            granule = BinaryPrimitives.ReadInt64LittleEndian(ogg[6..]);
            var sizes = ogg.Slice(27, ogg[26]);
            ogg = ogg[(27 + sizes.Length)..];
            foreach (int size in sizes)
            {
                ogg[..size].CopyTo(packet[bytes..]);
                bytes += size;
                ogg = ogg[size..];
                if (size == 255) continue;
                if (count == 0)
                {
                    if (!packet[..bytes].StartsWith("OpusHead"u8) || packet[9] != 1)
                        throw new InvalidDataException("Opus-Aufnahme in Mono erwartet.");
                    skip = BinaryPrimitives.ReadUInt16LittleEndian(packet[10..]) / 3;
                }
                else if (count > 1)
                    frames += decoder.Decode(packet[..bytes], decoded.AsSpan(frames), 1920, false);
                count++;
                bytes = 0;
            }
        }
        if (granule != (samples + skip) * 3 || frames < samples + skip)
            throw new InvalidDataException("Die Dauer der Opus-Aufnahme weicht von der Vorgabe ab.");
        return decoded[skip..(samples + skip)];
    }

    static void WritePcm(string path, ReadOnlySpan<float> pcm)
    {
        string temporary = Temporary(path);
        try
        {
            using (var output = File.Create(temporary)) output.Write(MemoryMarshal.AsBytes(pcm));
            File.Move(temporary, path, true);
        }
        finally { File.Delete(temporary); }
    }
}
