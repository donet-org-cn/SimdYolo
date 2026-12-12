using System.Buffers;
using System.Numerics;
using System.Runtime.Intrinsics.X86;

namespace SimdYolo;

/// <summary>按 16 个查询分块的 FP32 注意力。每个工作线程独占分数区，避免创建整张空间位置两两相乘的张量。</summary>
internal static class CpuAttention
{
    private const int Tile = 16;
    internal static bool Supported => Avx.IsSupported && Fma.IsSupported;

    private static bool CanTile(Tensor queries, Tensor keys, Tensor values)
    {
        if (!Supported || queries.Shape is not [> 0, > 0, >= 64 and <= 4096, > 0] ||
            keys.Rank != 4 || values.Rank != 4 || values.Shape[2] <= 0) return false;
        int batch = queries.Shape[0], heads = queries.Shape[1], n = queries.Shape[2], depth = queries.Shape[3];
        return n % Tile == 0 && keys.Shape.AsSpan().SequenceEqual([batch, heads, depth, n]) &&
            values.Shape[0] == batch && values.Shape[1] == heads && values.Shape[3] == n &&
            Tensor.Count(queries.Shape) == queries.Length && Tensor.Count(keys.Shape) == keys.Length && Tensor.Count(values.Shape) == values.Length;
    }

    internal static Tensor? TryApply(CpuBackend cpu, Tensor queries, Tensor keys, Tensor values, float scale)
    {
        if (!CanTile(queries, keys, values)) return null;
        int n = queries.Shape[2], depth = queries.Shape[3], channels = values.Shape[2];
        int planes = queries.Shape[0] * queries.Shape[1], tiles = n / Tile;
        var output = Tensor.TemporaryUninitialized(values.Shape);
        float[] q = queries.Data, k = keys.Data, v = values.Data, target = output.Data;
        var packed = Tensor.TemporaryUninitialized(keys.Shape).Data;
        for (int plane = 0; plane < planes; plane++)
            for (int col = 0; col < n; col += Tile)
                CpuGemm.Pack(k, packed, col, Tile, n, depth, plane * n * depth, (plane * n + col) * depth);

        // QK、缩放和逐行 Softmax 使用原来的 FP32 归约顺序。转置后恰好是第二次 GEMM 的 K×16 面板。
        var factor = new Vector<float>(scale);
        var pool = ArrayPool<float>.Shared;
        CpuScheduling.For(0, planes * tiles, cpu.Parallel,
            () => (scores: pool.Rent(Tile * n), weights: pool.Rent(Tile * n)),
            (index, _, local) =>
            {
                int plane = index / tiles, start = index % tiles * Tile;
                for (int col = 0; col < n; col += Tile)
                    CpuGemm.MultiplyAvx(q, packed, local.scores, Tile, n, depth, col, Tile,
                        bOffset: (plane * n + col) * depth, aOffset: (plane * n + start) * depth);
                for (int row = 0; row < Tile * n; row += n)
                {
                    for (int j = row; j < row + n; j += Vector<float>.Count)
                        (new Vector<float>(local.scores, j) * factor).CopyTo(local.scores, j);
                    TensorOps.SoftmaxRow(local.scores, local.scores, row, n);
                }
                CpuTranspose.PlaneSimd(local.scores, local.weights, 0, Tile, n);
                int offset = plane * channels * n;
                CpuGemm.MultiplyAvx(v, local.weights, target, channels, n, n, start, Tile, cOffset: offset, aOffset: offset);
                return local;
            },
            local => { pool.Return(local.scores); pool.Return(local.weights); });
        return output;
    }
}
