using System.Reflection;
using SimdYolo;

/// <summary>验证 YOLO26 姿态公式、实例附加字段、端到端解码及 GPU 单桶回归。</summary>
internal static class Yolo26Tests
{
    /// <summary>注册 CPU 和可选 Vulkan 回归。</summary>
    /// <param name="test">执行命名断言的测试回调。</param>
    /// <param name="vulkan">是否验证 Vulkan 解码和附件收集。</param>
    internal static void Run(Action<string, Action> test, bool vulkan)
    {
        test("YOLO26 pose SIMD matches independent half-pixel decoding across batches and tails", () =>
        {
            var method = typeof(Tensor).Assembly.GetType("SimdYolo.CpuPose")!.GetMethod("Decode", BindingFlags.NonPublic | BindingFlags.Static)!;
            foreach (int dimensions in new[] { 2, 3 }) foreach (bool yolo26 in new[] { false, true })
            {
                var input = new Tensor(Enumerable.Range(0, 2 * 5 * dimensions * 3 * 19).Select(i => MathF.Sin(i)).ToArray(), 2, 5 * dimensions, 3, 19);
                float[] original = (float[])input.Data.Clone(); var output = (Tensor)method.Invoke(null, [input, 5, dimensions, 8f, new ParallelOptions(), yolo26])!;
                for (int b = 0; b < 2; b++) for (int k = 0; k < 5; k++) for (int d = 0; d < dimensions; d++) for (int a = 0; a < 57; a++)
                {
                    int index = ((b * 5 + k) * dimensions + d) * 57 + a;
                    float expected = d == 2 ? 1f / (1f + MathF.Exp(-original[index])) : (original[index] * (yolo26 ? 1 : 2) + (d == 0 ? a % 19 : a / 19) + (yolo26 ? .5f : 0)) * 8;
                    Near(output.Data[index], expected);
                }
            }
        });
        test("YOLO26 end-to-end pose/mask payloads retain the selected detection row and skip NMS", () =>
        {
            var transform = new Letterbox(32, 32, 32, 32, 1, 1, 0, 0);
            var pose = new Tensor([1, 2, 20, 24, .9f, 0, 3, 4, .8f, 1, 2, 20, 24, .7f, 0, 13, 14, .6f], 1, 2, 9);
            var options = new DetectorOptions { Task = YoloTask.Pose, OutputLayout = OutputLayout.EndToEnd, KeypointCount = 1, ClassCount = 1 };
            var points = VisionDecoder.Decode([pose], transform, options);
            if (points.Count != 2 || points[0].Keypoints[0].X != 3 || points[1].Keypoints[0].X != 13) throw new Exception("End-to-end pose payload changed or NMS removed a row.");
            var masks = new Tensor([1, 2, 20, 24, .9f, 0, 3, 1, 2, 20, 24, .7f, 0, -3], 1, 2, 7);
            var prototype = new Tensor(Enumerable.Repeat(1f, 64).ToArray(), 1, 1, 8, 8);
            var instances = VisionDecoder.Decode([masks, prototype], transform, options with { Task = YoloTask.Segmentation });
            if (instances.Count != 2 || instances[0].Mask!.Probabilities.Max() < .9f || instances[1].Mask!.Probabilities.Max() > .1f) throw new Exception("Mask coefficients were not attached to selected rows.");
        });
        test("YOLO26 CPU TopK preserves extra channels, batches, classes and equal-score anchors", () => CheckTopK(null));
        test("YOLO26 CPU attention matches unfused nodes across batches, tile tails and public outputs", CheckAttention);
        if (!vulkan) return;
        test("YOLO26 Vulkan row Softmax covers offset views, workgroup tails and strided fallback", CheckSoftmax);
        test("YOLO26 Vulkan TopK keeps extra channels on device with offset views and batches", () => GpuTopKTests.WithGpu(backend => GpuTopKTests.WithFrame(backend, () => CheckTopK(backend))));
        test("YOLO26 Vulkan single-bin regression passes raw distances and pose uses new anchors", () => GpuTopKTests.WithGpu(backend => GpuTopKTests.WithFrame(backend, () =>
        {
            var type = typeof(Tensor).Assembly.GetType("SimdYolo.DeviceOps")!;
            var boxes = GpuTopKTests.DeviceTensor(backend, [1, 2, 3, 4], [1, 4, 1, 1], 3);
            var scores = GpuTopKTests.DeviceTensor(backend, [0], [1, 1, 1, 1], 3);
            var result = (Tensor)type.GetMethod("DecodeHead")!.Invoke(null, [boxes, scores, 1, 8f, true])!;
            float[] expected = [-4, -12, 28, 36, .5f]; for (int i = 0; i < expected.Length; i++) Near(result.Data[i], expected[i]);
            var raw = GpuTopKTests.DeviceTensor(backend, [1, 2, 0], [1, 3, 1, 1], 3);
            var points = (Tensor)type.GetMethod("DecodePose")!.Invoke(null, [raw, 1, 3, 8f, true])!;
            Near(points.Data[0], 12); Near(points.Data[1], 20); Near(points.Data[2], .5f);
        })));
    }

    private static void CheckAttention()
    {
        foreach (bool shared in new[] { false, true })
        {
            OnnxFixtures.Node[] nodes =
            [
                new("Transpose", ["images"], ["q"], [OnnxFixtures.Integers("perm", 0, 1, 3, 2)]),
                new("MatMul", ["q", "images"], ["scores"]),
                new("Mul", ["scores", "factor"], ["scaled"]),
                new("Softmax", ["scaled"], ["prob"], [OnnxFixtures.Integer("axis", -1)]),
                new("Transpose", ["prob"], ["weights"], [OnnxFixtures.Integers("perm", 0, 1, 3, 2)]),
                new("MatMul", ["images", "weights"], ["result"])
            ];
            var outputs = new List<(string, int[], int)> { ("result", [-1, 3, -1, -1], 1) };
            if (shared) outputs.Add(("prob", [-1, 3, -1, -1], 1));
            string path = OnnxFixtures.Write($"attention-{shared}", [-1, 3, -1, -1], nodes, [new("factor", [.17677669f], [])], outputs.ToArray());
            var options = new DetectorOptions { Device = ComputeDevice.Cpu, CpuThreads = 3 };
            using var expected = new YoloDetector(path, options with { LayerCompleted = _ => { } });
            using var actual = new YoloDetector(path, options);
            bool supported = System.Runtime.Intrinsics.X86.Avx.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported;
            if (Fused(expected) || Fused(actual) != (!shared && supported)) throw new Exception("Incorrect ONNX attention fusion guard.");
            Tensor? held = null; float[]? copy = null;
            foreach (var (batch, depth, n) in new[] { (2, 7, 64), (1, 17, 79), (1, 32, 400), (2, 19, 64) })
            {
                var input = new Tensor(Enumerable.Range(0, batch * 3 * depth * n).Select(i => MathF.Sin(i * .23f + n)).ToArray(), batch, 3, depth, n);
                var reference = expected.PredictRaw(input);
                var output = actual.PredictRaw(input);
                if (output.Length != outputs.Count || held is not null && !held.Data.AsSpan().SequenceEqual(copy)) throw new Exception("Attention lost a public result.");
                for (int i = 0; i < output.Length; i++)
                    if (!output[i].Shape.SequenceEqual(reference[i].Shape) || !output[i].Data.AsSpan().SequenceEqual(reference[i].Data))
                        throw new Exception($"Attention output differs for {batch}x{depth}x{n}.");
                held = output[0]; copy = held.Data.ToArray();
            }
        }

        static bool Fused(YoloDetector detector)
        {
            const BindingFlags flags = BindingFlags.NonPublic | BindingFlags.Instance;
            object model = typeof(YoloDetector).GetField("model", flags)!.GetValue(detector)!;
            object nodes = model.GetType().GetField("attentionNodes", flags)!.GetValue(model)!;
            return ((System.Collections.IEnumerable)nodes).Cast<object>().Any();
        }
    }

    private static void CheckSoftmax()
    {
        GpuTopKTests.WithGpu(backend =>
        {
            foreach (var (size, inner) in new[] { (63, 1), (64, 1), (129, 1), (400, 1), (1024, 1), (1025, 1), (400, 3) })
            {
                const int rows = 7;
                var data = Enumerable.Range(0, rows * size * inner).Select(i => 1000f + 35 * MathF.Cos(i * .02f)).ToArray();
                GpuTopKTests.WithFrame(backend, () =>
                {
                    var input = GpuTopKTests.DeviceTensor(backend, data, [rows, size, inner], 7);
                    var output = TensorOps.Softmax(input, 1).Data;
                    for (int row = 0; row < rows; row++)
                        for (int j = 0; j < inner; j++)
                        {
                            int offset = row * size * inner + j;
                            double sum = 0;
                            for (int i = 0; i < size; i++) sum += Math.Exp(data[offset + i * inner] - 1035.0);
                            for (int i = 0; i < size; i++)
                            {
                                int pos = offset + i * inner;
                                float value = (float)(Math.Exp(data[pos] - 1035.0) / sum);
                                if (!float.IsFinite(output[pos]) || Math.Abs(output[pos] - value) > 2e-6f)
                                    throw new Exception($"Softmax mismatch at {size}x{inner}, element {pos}.");
                            }
                        }
                });
            }
        });
    }

    /// <summary>以独立候选排序检查 CPU 或 GPU 的框与附加字段收集。</summary>
    /// <param name="backend">GPU 后端；null 验证 CPU。</param>
    private static void CheckTopK(VulkanBackend? backend)
    {
        const int batch = 2, anchors = 37, classes = 3, extra = 7, maximum = 13, fields = 6 + extra;
        var source = new Tensor(batch, 4 + classes + extra, anchors);
        for (int b = 0; b < batch; b++) for (int c = 0; c < source.Shape[1]; c++) for (int a = 0; a < anchors; a++)
            source.Data[(b * source.Shape[1] + c) * anchors + a] = c is >= 4 and < 7 ? (a % 11) * .01f + c * .1f : b * 10000 + c * 100 + a;
        MethodInfo select = typeof(Tensor).Assembly.GetType("SimdYolo.PtModel")!.GetMethod("EndToEndTopK", BindingFlags.NonPublic | BindingFlags.Static)!;
        Tensor output = backend is null ? (Tensor)select.Invoke(null, [source, maximum, classes])! :
            (Tensor)typeof(VulkanBackend).GetMethod("TryEndToEndTopK", BindingFlags.NonPublic | BindingFlags.Instance)!.Invoke(backend, [GpuTopKTests.DeviceTensor(backend, source.Data, source.Shape, 3), maximum, classes])!;
        if (!output.Shape.SequenceEqual([batch, maximum, fields])) throw new Exception("TopK lost instance fields.");
        for (int b = 0; b < batch; b++)
        {
            int offset = b * source.Shape[1] * anchors;
            var selected = Enumerable.Range(0, anchors).OrderByDescending(a => Enumerable.Range(0, classes).Max(c => source.Data[offset + (c + 4) * anchors + a])).ThenBy(a => a).Take(maximum).ToArray();
            var best = selected.SelectMany(a => Enumerable.Range(0, classes).Select(c => (Anchor: a, Class: c, Score: source.Data[offset + (c + 4) * anchors + a]))).OrderByDescending(item => item.Score).ThenBy(item => item.Anchor).ThenBy(item => item.Class).Take(maximum).ToArray();
            for (int i = 0; i < maximum; i++)
            {
                int target = (b * maximum + i) * fields; var item = best[i];
                for (int c = 0; c < 4; c++) Near(output.Data[target + c], source.Data[offset + c * anchors + item.Anchor]);
                Near(output.Data[target + 4], item.Score); Near(output.Data[target + 5], item.Class);
                for (int c = 0; c < extra; c++) Near(output.Data[target + 6 + c], source.Data[offset + (classes + 4 + c) * anchors + item.Anchor]);
            }
        }

        var detection = new Tensor(batch, 4 + classes, anchors);
        var payload = new Tensor(batch, extra, anchors);
        for (int b = 0; b < batch; b++)
        {
            int start = b * source.Shape[1] * anchors;
            Array.Copy(source.Data, start, detection.Data, b * (4 + classes) * anchors, (4 + classes) * anchors);
            Array.Copy(source.Data, start + (4 + classes) * anchors, payload.Data, b * extra * anchors, extra * anchors);
        }
        Tensor splitOutput;
        if (backend is null)
        {
            var levels = TensorOps.Split(payload, 2, [11, anchors - 11]);
            var cpu = typeof(Tensor).Assembly.GetType("SimdYolo.CpuEndToEnd")!
                .GetMethod("SelectPtWithExtras", BindingFlags.NonPublic | BindingFlags.Static)!;
            splitOutput = (Tensor)cpu.Invoke(null, [detection, maximum, classes, levels])!;
        }
        else
        {
            var gpu = typeof(VulkanBackend).GetMethod("TryEndToEndTopKWithExtras", BindingFlags.NonPublic | BindingFlags.Instance)!;
            splitOutput = (Tensor)gpu.Invoke(backend, [GpuTopKTests.DeviceTensor(backend, detection.Data, detection.Shape, 5),
                GpuTopKTests.DeviceTensor(backend, payload.Data, payload.Shape, 11), maximum, classes])!;
        }
        if (!splitOutput.Shape.SequenceEqual(output.Shape) || !splitOutput.Data.AsSpan().SequenceEqual(output.Data))
            throw new Exception("Separate instance payloads changed TopK placement or scores.");
    }

    /// <summary>检查 FP32 值在绝对容差内接近独立参考值。</summary>
    /// <param name="actual">实际结果。</param>
    /// <param name="expected">独立期望结果。</param>
    /// <exception cref="Exception">结果非有限或偏差超过容差。</exception>
    private static void Near(float actual, float expected) { if (!float.IsFinite(actual) || MathF.Abs(actual - expected) > .0001f) throw new Exception($"{actual} != {expected}"); }
}
