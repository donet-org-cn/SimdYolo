using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace SimdYolo;

public static partial class ImagePreprocessor
{
    internal sealed class ColumnMap
    {
        internal readonly int SourceWidth;
        internal readonly int[] Left, Right;
        internal readonly float[] Fraction;
        internal readonly int GatherColumns;

        internal ColumnMap(int width, int resizedWidth)
        {
            SourceWidth = width;
            Left = new int[resizedWidth];
            Right = new int[resizedWidth];
            Fraction = new float[resizedWidth];
            for (int x = 0; x < resizedWidth; x++)
            {
                float coordinate = Math.Clamp((x + .5f) * width / resizedWidth - .5f, 0, width - 1);
                int left = (int)coordinate, right = Math.Min(left + 1, width - 1);
                Left[x] = left * 3;
                Right[x] = right * 3;
                Fraction[x] = coordinate - left;
                // Each gather reads four bytes for three channels. The last source pixel is scalar.
                if (right < width - 1) GatherColumns = x + 1;
            }
        }
    }

    private static unsafe int ResizeRgbVectors(byte* top, byte* bottom, float* r, float* g, float* b,
                                               ColumnMap columns, float wy, float fy)
    {
        if (!Avx2.IsSupported) return 0;
        int x = 0;
        var upperWeight = Vector256.Create(wy);
        var lowerWeight = Vector256.Create(fy);
        var mask = Vector256.Create(255);
        ref int left = ref MemoryMarshal.GetArrayDataReference(columns.Left);
        ref int right = ref MemoryMarshal.GetArrayDataReference(columns.Right);
        ref float fraction = ref MemoryMarshal.GetArrayDataReference(columns.Fraction);
        for (; x <= columns.GatherColumns - 8; x += 8)
        {
            var lx = Vector256.LoadUnsafe(ref left, (nuint)x);
            var rx = Vector256.LoadUnsafe(ref right, (nuint)x);
            var fx = Vector256.LoadUnsafe(ref fraction, (nuint)x);
            var wx = Vector256<float>.One - fx;
            var tl = Avx2.GatherVector256((int*)top, lx, 1);
            var tr = Avx2.GatherVector256((int*)top, rx, 1);
            var bl = Avx2.GatherVector256((int*)bottom, lx, 1);
            var br = Avx2.GatherVector256((int*)bottom, rx, 1);
            Interpolate(tl & mask, tr & mask, bl & mask, br & mask, wx, fx, upperWeight, lowerWeight).Store(r + x);
            Interpolate((tl >>> 8) & mask, (tr >>> 8) & mask, (bl >>> 8) & mask, (br >>> 8) & mask, wx, fx, upperWeight, lowerWeight).Store(g + x);
            Interpolate((tl >>> 16) & mask, (tr >>> 16) & mask, (bl >>> 16) & mask, (br >>> 16) & mask, wx, fx, upperWeight, lowerWeight).Store(b + x);
        }
        return x;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Interpolate(Vector256<int> tl, Vector256<int> tr, Vector256<int> bl, Vector256<int> br,
                                                Vector256<float> wx, Vector256<float> fx, Vector256<float> wy, Vector256<float> fy)
    {
        var upper = Vector256.ConvertToSingle(tl) * wx + Vector256.ConvertToSingle(tr) * fx;
        var lower = Vector256.ConvertToSingle(bl) * wx + Vector256.ConvertToSingle(br) * fx;
        return (upper * wy + lower * fy) / Vector256.Create(255f);
    }

    private static unsafe void CopyRgbRow(byte* row, float* r, float* g, float* b, int width)
    {
        int x = 0;
        if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported && BitConverter.IsLittleEndian)
        {
            var rgb = Vector128.Create((byte)0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255);
            var mask = Vector128.Create(255);
            for (; x <= width - 6; x += 4)
            {
                var packed = Vector128.Shuffle(Vector128.Load(row + 3 * x), rgb).AsInt32();
                (Vector128.ConvertToSingle(packed & mask) / Vector128.Create(255f)).Store(r + x);
                (Vector128.ConvertToSingle((packed >>> 8) & mask) / Vector128.Create(255f)).Store(g + x);
                (Vector128.ConvertToSingle(packed >>> 16) / Vector128.Create(255f)).Store(b + x);
            }
        }
        for (; x < width; x++)
        {
            r[x] = row[3 * x] / 255f;
            g[x] = row[3 * x + 1] / 255f;
            b[x] = row[3 * x + 2] / 255f;
        }
    }
}
