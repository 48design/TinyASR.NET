// C# adaptation of TinyASR under Apache-2.0. See NOTICE.md for source and changes.
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

[assembly: System.Runtime.CompilerServices.InternalsVisibleTo("TinyAsr")]

namespace TinyAsr.Int4;

public enum Kernel { Auto, Scalar, Avx2, AvxVnni, Avx512, Vector128 }

/// <summary>Immutable INT4 weights. Inputs and outputs are contiguous row-major matrices.</summary>
public sealed unsafe partial class Int4Matrix : IDisposable
{
    private readonly int n, k, group, groups, width, weightBytes;
    private readonly AlignedBuffer storage;
    public Kernel Kernel { get; }

    /// <param name="codes">N × K signed weight codes, one per element in [-8, 7].</param>
    /// <param name="scales">N × (K / group) weight scales.</param>
    public Int4Matrix(int n, int k, int group, ReadOnlySpan<sbyte> codes,
        ReadOnlySpan<float> scales, Kernel kernel = Kernel.Auto)
        : this(n, k, group, Validate(n, k, group, codes, scales, kernel))
    {
        Pack(codes, scales);
    }

    private static Kernel Validate(int n, int k, int group, ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales, Kernel kernel)
    {
        Int4Workspace.Validate(k, group);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
        if (codes.Length != (long)n * k || scales.Length != codes.Length / group)
            throw new ArgumentException("Weight or scale dimensions do not match.");
        if (codes.ContainsAnyExceptInRange((sbyte)-8, (sbyte)7))
            throw new ArgumentOutOfRangeException(nameof(codes));

        return kernel;
    }

    private Int4Matrix(int n, int k, int group, Kernel kernel)
    {
        Int4Workspace.Validate(k, group);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
        bool vnni = AvxVnni.IsSupported && Avx2.IsSupported;
        bool wide = AvxVnni.V512.IsSupported && Avx512BW.IsSupported;
        Kernel = kernel switch
        {
            Kernel.Auto => wide ? Kernel.Avx512 : vnni ? Kernel.AvxVnni :
                Avx2.IsSupported ? Kernel.Avx2 : Vector128.IsHardwareAccelerated ? Kernel.Vector128 : Kernel.Scalar,
            Kernel.Vector128 when !Vector128.IsHardwareAccelerated => throw new PlatformNotSupportedException("128-bit SIMD required."),
            Kernel.Avx512 when !wide => throw new PlatformNotSupportedException("AVX-512 VNNI required."),
            Kernel.AvxVnni when !vnni => throw new PlatformNotSupportedException("AVX-VNNI required."),
            Kernel.Avx2 when !Avx2.IsSupported => throw new PlatformNotSupportedException("AVX2 required."),
            Kernel.Scalar or Kernel.Vector128 or Kernel.Avx2 or Kernel.AvxVnni or Kernel.Avx512 => kernel,
            _ => throw new ArgumentOutOfRangeException(nameof(kernel))
        };
        (this.n, this.k, this.group, groups) = (n, k, group, k / group);
        width = Kernel == Kernel.Avx512 ? 16 : 8;
        int padded = checked((n + width - 1) / width * width);
        weightBytes = checked(padded * (k / 2));
        storage = new AlignedBuffer(checked((nuint)weightBytes + (nuint)padded * (nuint)groups * 4));
    }

    // TZF already stores two unsigned codes per byte. Avoid expanding the entire
    // layer to signed bytes and applying the zero point a second time.
    internal static Int4Matrix FromTzf(int n, int k, ReadOnlySpan<byte> bytes, ReadOnlySpan<float> scales)
    {
        if (k % 64 != 0 || bytes.Length != (long)n * k / 2 || scales.Length != (long)n * k / 64)
            throw new InvalidDataException("Invalid INT4 storage.");
        var matrix = new Int4Matrix(n, k, 64, Kernel.Auto);
        int width = matrix.width, groups = k / 64;
        byte* w = (byte*)matrix.storage.DangerousGetHandle();
        float* sw = (float*)(w + matrix.weightBytes);
        for (int j = 0; j < n; j++)
        {
            int lane = j % width, panel = j - lane;
            byte* dst = w + panel * (k / 2) + lane * 4;
            int first = j * (k / 2);
            for (int t = first; t < first + k / 2; t += 4, dst += width * 4)
            {
                int a = bytes[t], b = bytes[t + 1], c = bytes[t + 2], d = bytes[t + 3];
                dst[0] = (byte)((a & 15) | (c << 4));
                dst[1] = (byte)((a >> 4) | (c & 240));
                dst[2] = (byte)((b & 15) | (d << 4));
                dst[3] = (byte)((b >> 4) | (d & 240));
            }
            for (int g = 0; g < groups; g++)
                sw[panel * groups + g * width + lane] = scales[j * groups + g] / 16f;
        }
        GC.KeepAlive(matrix);
        return matrix;
    }

    internal static Int4Matrix ReadPacked(Stream input, int rows, int columns)
    {
        var matrix = new Int4Matrix(rows, columns, 64, Kernel.Auto);
        try { matrix.Transfer(input, false); return matrix; }
        catch { matrix.Dispose(); throw; }
    }

    internal void WritePacked(Stream output) => Transfer(output, true);

    private void Transfer(Stream stream, bool write)
    {
        bool held = false;
        try
        {
            storage.DangerousAddRef(ref held);
            int length = checked(weightBytes + weightBytes / (group / 8));
            var span = new Span<byte>((void*)storage.DangerousGetHandle(), length);
            if (write) stream.Write(span);
            else stream.ReadExactly(span);
        }
        finally { if (held) storage.DangerousRelease(); }
    }

    // One lane per output. Low and high nibbles carry consecutive four-element dot products.
    // Pre-bias by 8 at load time so the inner loop only needs unsigned nibble extraction.
    private void Pack(ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales)
    {
        byte* w = (byte*)storage.DangerousGetHandle();
        float* sw = (float*)(w + weightBytes);
        for (int j = 0; j < n; j++)
        {
            int panel = j / width * width, lane = j % width;
            byte* dst = w + panel * (k / 2) + lane * 4;
            for (int t = 0; t < k; t += 8, dst += width * 4)
            {
                int i = j * k + t;
                for (int b = 0; b < 4; b++)
                    dst[b] = (byte)((codes[i + b] + 8) | ((codes[i + b + 4] + 8) << 4));
            }
            for (int c = 0; c < groups; c++)
                sw[panel * groups + c * width + lane] = scales[j * groups + c] / 16f;
        }
        GC.KeepAlive(storage);
    }

    /// <summary>Compute A × Wᵀ plus optional bias. Use finite inputs with representable quantization scales.</summary>
    public void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> bias,
        Span<float> output, Int4Workspace scratch)
    {
        ArgumentNullException.ThrowIfNull(scratch);
        int m = input.Length / k;
        if (m == 0 || input.Length % k != 0 || output.Length != (long)m * n ||
            (!bias.IsEmpty && bias.Length != n) || scratch.K != k || scratch.Group != group ||
            input.Overlaps(output) || bias.Overlaps(output))
            throw new ArgumentException("Invalid dimensions, workspace, or overlapping output.");

        int[] buffer = scratch.Acquire();
        bool held = false;
        try
        {
            storage.DangerousAddRef(ref held);
            fixed (int* raw = buffer)
            fixed (float* x = input, b = bias, y = output)
            {
                byte* w = (byte*)storage.DangerousGetHandle();
                float* sw = (float*)(w + weightBytes);
                var a = new Activations(raw, k, groups);
                for (int row = 0; row < m; row += Int4Workspace.Rows)
                {
                    int rows = Math.Min(m - row, Int4Workspace.Rows);
                    a.Quantize(x + row * k, rows * groups, group, Kernel);
                    Run(a, rows, w, sw, b, y + row * n);
                }
            }
        }
        finally
        {
            if (held) storage.DangerousRelease();
            scratch.Release();
        }
    }

    public void Dispose() => storage.Dispose();
}
