// C# adaptation of TinyASR under Apache-2.0. See NOTICE.md for source and changes.
using System.Buffers;
using System.Runtime.InteropServices;

namespace TinyAsr.Int4;

/// <summary>Reusable scratch for one concurrent stream and a fixed (K, group) pair.</summary>
public sealed class Int4Workspace : IDisposable
{
    internal const int Rows = 32;
    internal readonly int K, Group;
    private readonly int[] buffer;
    private int state;

    public Int4Workspace(int k, int group)
    {
        Validate(k, group);
        K = k;
        Group = group;
        buffer = ArrayPool<int>.Shared.Rent(checked(Rows * (k / 4 + 2 * (k / group))));
    }

    internal static void Validate(int k, int group)
    {
        if (group is <= 0 or > 65536 || group % 16 != 0)
            throw new ArgumentOutOfRangeException(nameof(group));
        if (k <= 0 || k % group != 0)
            throw new ArgumentOutOfRangeException(nameof(k));
    }

    internal int[] Acquire()
    {
        int prior = Interlocked.CompareExchange(ref state, 1, 0);
        ObjectDisposedException.ThrowIf(prior == 2, this);
        if (prior != 0) throw new InvalidOperationException("Use one workspace per stream.");
        return buffer;
    }

    internal void Release() => Volatile.Write(ref state, 0);

    public void Dispose()
    {
        switch (Interlocked.CompareExchange(ref state, 2, 0))
        {
            case 0: ArrayPool<int>.Shared.Return(buffer, clearArray: true); break;
            case 1: throw new InvalidOperationException("Workspace is in use.");
        }
    }
}

internal unsafe sealed class AlignedBuffer : SafeHandle
{
    public AlignedBuffer(nuint bytes) : base(0, true)
    {
        nuint size = checked(bytes + 63) & ~(nuint)63;
        void* p = NativeMemory.AlignedAlloc(size, 64);
        NativeMemory.Clear(p, size);
        SetHandle((nint)p);
    }

    public override bool IsInvalid => handle == 0;
    protected override bool ReleaseHandle()
    {
        NativeMemory.AlignedFree((void*)handle);
        return true;
    }
}
