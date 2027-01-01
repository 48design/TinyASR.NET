// Adapted from TinyASR's x86 integer projections, Apache-2.0.
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;

namespace TinyAsr;

internal sealed class Int8Projection
{
    readonly int n, k;
    readonly byte[] panels;
    readonly byte[]? plain;
    readonly float[] scales;
    internal Int8Projection(byte[] weights, float[] scales, int inputs)
    {
        k = inputs;
        n = scales.Length;
        this.scales = scales;
        if (!AvxVnni.V512.IsSupported) { plain = weights; panels = []; return; }
        panels = new byte[weights.Length];
        for (int j = 0; j < n; j++)
            for (int i = 0; i < k; i++)
                panels[(j / 16) * 16 * k + i / 4 * 64 + j % 16 * 4 + i % 4] = (byte)(weights[j * k + i] ^ 128);
    }

    internal void Run(float[] x, float[] y, float[]? bias)
    {
        Span<sbyte> codes = stackalloc sbyte[k];
        var words = MemoryMarshal.Cast<sbyte, int>(codes);
        for (int i = 0; i < x.Length / k; i++)
        {
            var a = x.AsSpan(i * k, k);
            float max = 0;
            foreach (float v in a) max = MathF.Max(max, MathF.Abs(v));
            float inv = max == 0 ? 0 : 127 / max;
            int sum = 0;
            for (int j = 0; j < k; j++)
            {
                float v = a[j] * inv;
                sum += codes[j] = (sbyte)(v + MathF.CopySign(.5f, v));
            }
            if (plain != null)
            {
                for (int j = 0; j < n; j++)
                {
                    int dot = 0;
                    for (int p = 0; p < k; p++) dot += codes[p] * (sbyte)plain[j * k + p];
                    y[i * n + j] = dot * (scales[j] * (max / 127)) + (bias?[j] ?? 0);
                }
                continue;
            }
            var offset = Vector512.Create(128 * sum);
            for (int j = 0; j < n; j += 16)
            {
                var lo = Vector512<int>.Zero;
                var hi = lo;
                for (int p = 0, b = j * k; p < words.Length; p += 2, b += 128)
                {
                    lo = AvxVnni.V512.MultiplyWideningAndAdd(lo, Vector512.LoadUnsafe(ref panels[b]), Vector512.Create(words[p]).AsSByte());
                    hi = AvxVnni.V512.MultiplyWideningAndAdd(hi, Vector512.LoadUnsafe(ref panels[b + 64]), Vector512.Create(words[p + 1]).AsSByte());
                }
                var f = Vector512.ConvertToSingle(lo + hi - offset) * (Vector512.LoadUnsafe(ref scales[j]) * (max / 127));
                if (bias != null) f += Vector512.LoadUnsafe(ref bias[j]);
                f.StoreUnsafe(ref y[i * n + j]);
            }
        }
    }
}
