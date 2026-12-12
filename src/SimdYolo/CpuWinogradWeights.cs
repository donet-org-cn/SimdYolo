using System.Runtime.CompilerServices;

namespace SimdYolo;

/// <summary>将每个变换坐标直接写入目标 GEMM 的权重布局，避免长期保留两份变换后的权重。</summary>
internal sealed class CpuWinogradWeights
{
    private readonly int group;
    internal int Rows { get; }
    internal int Depth { get; }
    internal float[][] Values { get; }
    internal CpuPackedGemm.Matrix[]? Panels16 { get; }
    internal CpuPointwise24.Matrix[]? Panels24 { get; }

    private CpuWinogradWeights(int coordinates, int rows, int depth, int group)
    {
        this.group = group;
        Rows = rows;
        Depth = depth;
        int length = checked(((rows + group - 1) / group) * group * depth);
        Values = new float[coordinates][];
        // 最后一组的缺行需要保留为零。
        for (int i = 0; i < coordinates; i++) Values[i] = new float[length];
        if (group == 6) Panels16 = Array.ConvertAll(Values, data => new CpuPackedGemm.Matrix(data, rows, depth));
        if (group == 4) Panels24 = Array.ConvertAll(Values, data => new CpuPointwise24.Matrix(data, rows, depth));
    }

    internal int Index(int row, int channel)
        => (row / group * Depth + channel) * group + row % group;

    // 同一权重可在动态尺寸下切换 16 列和 24 列内核。只为实际用过的布局分配空间。
    internal sealed class Cache(int coordinates, Action<Tensor, CpuWinogradWeights> transform)
    {
        private readonly ConditionalWeakTable<Tensor, CpuWinogradWeights> standard = new();
        private readonly ConditionalWeakTable<Tensor, CpuWinogradWeights> wide = new();

        internal CpuWinogradWeights Get(Tensor weight, bool use24)
        {
            if (!weight.IsConstant) return Create(weight, 1);
            var cache = use24 ? wide : standard;
            if (cache.TryGetValue(weight, out var result)) return result;
            return cache.GetValue(weight, w => Create(w, use24 ? 4 : CpuPackedGemm.Use(w.Shape[0]) ? 6 : 1));
        }

        private CpuWinogradWeights Create(Tensor weight, int group)
        {
            var result = new CpuWinogradWeights(coordinates, weight.Shape[0], weight.Shape[1], group);
            transform(weight, result);
            return result;
        }
    }
}
