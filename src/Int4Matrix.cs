// C# adaptation of TinyASR under Apache-2.0. See NOTICE.md for source and changes.
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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
    {
        Int4Workspace.Validate(k, group);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
        if (codes.Length != (long)n * k || scales.Length != codes.Length / group)
            throw new ArgumentException("Weight or scale dimensions do not match.");
        if (codes.ContainsAnyExceptInRange((sbyte)-8, (sbyte)7))
            throw new ArgumentOutOfRangeException(nameof(codes));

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
        int padded = (n + width - 1) / width * width;
        weightBytes = checked(padded * (k / 2));
        storage = new AlignedBuffer(checked((nuint)weightBytes + (nuint)padded * (nuint)groups * 4));
        Pack(codes, scales);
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
