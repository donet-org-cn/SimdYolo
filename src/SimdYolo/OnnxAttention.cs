namespace SimdYolo;

internal sealed partial class OnnxModel
{
    private readonly HashSet<OnnxNode> attentionNodes = new(ReferenceEqualityComparer.Instance);

    // 只合并单一消费者的连续子图。公开中间输出和逐节点计时仍使用原有图。
    private void FuseCpuAttention()
    {
        if (ops.Backend is not CpuBackend || trace is not null || graph.Opset < 13 || !CpuAttention.Supported) return;
        var nodes = graph.Nodes;
        if (!nodes.Any(node => node.Op == "Softmax")) return;
        var uses = nodes.SelectMany(node => node.Inputs).Concat(graph.Outputs).CountBy(name => name).ToDictionary();
        bool Feeds(OnnxNode node, string input) => input.Length != 0 && node.Outputs is [var output] &&
            output == input && uses[output] == 1;
        for (int i = 0; i + 4 < nodes.Count; i++)
        {
            var dot = nodes[i];
            if (dot.Op != "MatMul" || dot.Inputs.Length != 2) continue;
            var mul = nodes[i + 1];
            var softmax = nodes[i + 2];
            var transpose = nodes[i + 3];
            var result = nodes[i + 4];
            if (mul.Op != "Mul" || mul.Inputs.Length != 2 || !Feeds(dot, mul.Inputs[0]) ||
                !graph.Weights.TryGetValue(mul.Inputs[1], out var scale) || scale.Rank != 0 ||
                softmax.Op != "Softmax" || softmax.Inputs.Length != 1 || !Feeds(mul, softmax.Inputs[0]) ||
                softmax.Int("axis", -1) != -1 ||
                transpose.Op != "Transpose" || transpose.Inputs.Length != 1 || !Feeds(softmax, transpose.Inputs[0]) ||
                !transpose.Ints("perm").AsSpan().SequenceEqual([0, 1, 3, 2]) ||
                result.Op != "MatMul" || result.Inputs.Length != 2 || result.Outputs.Length != 1 || !Feeds(transpose, result.Inputs[1])) continue;
            var fused = new OnnxNode(result.Name, "_CpuAttention",
                [dot.Inputs[0], dot.Inputs[1], result.Inputs[0], mul.Inputs[1]], result.Outputs, []);
            attentionNodes.Add(fused);
            nodes[i] = fused;
            nodes.RemoveRange(i + 1, 4);
        }
    }

    private Tensor ExecuteCpuAttention(Tensor queries, Tensor keys, Tensor values, Tensor scale)
    {
        if (CpuAttention.TryApply((CpuBackend)ops.Backend, queries, keys, values, scale.Data[0]) is { } output)
            return output;
        // 动态形状、批次广播或非方形分数矩阵不符合分块条件时按原节点计算。
        var scores = TensorOps.Arithmetic(ops.MatMul(queries, keys), scale, 12);
        return ops.MatMul(values, TensorOps.Transpose(TensorOps.Softmax(scores, -1), [0, 1, 3, 2]));
    }
}
