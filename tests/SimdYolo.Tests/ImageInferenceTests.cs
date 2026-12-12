using SimdYolo;
using System.Reflection;

internal static class ImageInferenceTests
{
    internal static void Run(Action<string, Action> test, bool vulkan)
    {
        test("RGB24 SIMD letterbox matches independent scalar sampling including tightly bounded rows", CheckLetterbox);
        test("Dense image head SIMD threshold preserves ties, NaNs, cutoffs and tails", CheckDenseThreshold);
        if (vulkan) test("Dense image head Vulkan reduction handles offset views, ties, NaNs and fallback layouts", CheckDenseReduction);
        if (vulkan) test("Dense image head Vulkan replay preserves NMS, raw outputs, masks, poses and image strides", CheckDenseReplay);
        foreach (var device in vulkan ? new[] { ComputeDevice.Cpu, ComputeDevice.Vulkan } : [ComputeDevice.Cpu])
        {
            test($"Alternating PT box and full output on {device}", () => CheckPredictionModes(device));
            test($"Nearest resize and residual add on {device}", () => CheckResizeAdd(device));
        }
    }

    private static void CheckDenseThreshold()
    {
        const int anchors = 291, classes = 80;
        var head = new Tensor(1, 4 + classes, anchors);
        for (int i = 0; i < anchors; i++)
        {
            head.Data[i] = 4 + i * 3;
            head.Data[anchors + i] = 4;
            head.Data[2 * anchors + i] = head.Data[3 * anchors + i] = 2;
            head.Data[5 * anchors + i] = float.NaN;
        }
        foreach (int i in new[] { 0, 31, 63, 96, 127, 256, 290 })
            head.Data[83 * anchors + i] = head.Data[6 * anchors + i] = .5f;
        head.Data[83 * anchors + 222] = .9f;
        head.Data[83 * anchors + 223] = float.PositiveInfinity;
        var transposed = TensorOps.Transpose(head, [0, 2, 1]);
        var transform = new Letterbox(1024, 8, 1024, 8, 1, 1, 0, 0);
        foreach (float threshold in new[] { 0, .5f, MathF.BitIncrement(.5f), 1 })
        {
            var options = new DetectorOptions { ClassCount = classes, Confidence = threshold };
            var expected = DetectionDecoder.Decode(transposed, transform, options with { OutputLayout = OutputLayout.ChannelsLast });
            var result = DetectionDecoder.Decode(head, transform, options with { OutputLayout = OutputLayout.ChannelsFirst });
            if (!result.SequenceEqual(expected) || threshold == .5f && (result.Count != 8 || result[1].ClassId != 2))
                throw new Exception("Dense head filtering changed a score or class.");
        }
    }

    private static void CheckDenseReduction()
    {
        var method = typeof(VulkanBackend).GetMethod("TryReduceImageClasses", BindingFlags.Instance | BindingFlags.NonPublic)!;
        using var gpu = new VulkanBackend();
        foreach (int anchors in new[] { 255, 256, 289, 8400 })
        {
            GpuTopKTests.WithFrame(gpu, () =>
            {
                const int classes = 80;
                var values = new float[(classes + 4) * anchors];
                for (int i = 0; i < anchors; i++)
                {
                    values[i] = i;
                    values[4 * anchors + i] = float.NaN;
                    values[6 * anchors + i] = .25f;
                    values[83 * anchors + i] = (i & 1) == 0 ? .25f : .7f;
                }
                var source = GpuTopKTests.DeviceTensor(gpu, values, [1, classes + 4, anchors], 7);
                Tensor[] head = [source];
                var options = new DetectorOptions { Task = YoloTask.Detection, ClassCount = classes };
                bool Reduce(DetectorOptions config) => (bool)method.Invoke(gpu, [head, config])!;
                if (Reduce(options with { OutputLayout = OutputLayout.ChannelsLast }) ||
                    Reduce(options with { OutputLayout = OutputLayout.EndToEnd }) ||
                    Reduce(options with { ClassCount = classes - 1 }) || !ReferenceEquals(head[0], source))
                    throw new Exception("A non-matching detection layout was reduced.");
                if (Reduce(options) != (anchors >= 256)) throw new Exception("Unexpected class reduction dispatch.");
                if (anchors < 256) return;
                if (!head[0].Shape.AsSpan().SequenceEqual([1, 6, anchors])) throw new Exception("Wrong reduced shape.");
                float[] reduced = head[0].Data;
                for (int i = 0; i < anchors; i++)
                    if (reduced[i] != i || reduced[4 * anchors + i] != values[83 * anchors + i] ||
                        reduced[5 * anchors + i] != ((i & 1) == 0 ? 2 : 79))
                        throw new Exception("Incorrect class, confidence or offset in compact image head.");
            });
        }
    }

    private static void CheckDenseReplay()
    {
        const int size = 17, count = size * size, classes = 20;
        foreach (var task in new[] { YoloTask.Detection, YoloTask.Segmentation, YoloTask.Pose })
        {
            int fields = 4 + classes + (task == YoloTask.Detection ? 0 : 3);
            var weights = new float[fields * 3];
            var bias = new float[fields];
            bias[0] = bias[1] = 8;
            bias[2] = bias[3] = 5;
            weights[6 * 3] = weights[9 * 3] = 1; // 同分时选择类别 2。
            weights[23 * 3 + 2] = 1;
            for (int i = 24; i < fields; i++) weights[i * 3 + i % 3] = 1;
            var nodes = new List<OnnxFixtures.Node> { new("Conv", ["images", "w", "b"], ["grid"]), new("Reshape", ["grid", "shape"], ["head"]) };
            var outputs = new List<(string, int[], int)> { ("head", [1, fields, count], 1) };
            if (task == YoloTask.Segmentation)
            {
                nodes.Add(new("Sigmoid", ["images"], ["proto"]));
                outputs.Add(("proto", [1, 3, size, size], 1));
            }
            string path = OnnxFixtures.Write($"dense-replay-{task}", [1, 3, size, size], nodes.ToArray(),
                [new("w", weights, [fields, 3, 1, 1]), new("b", bias, [fields]), new("shape", [1, fields, count], [3], 7)], outputs.ToArray());
            var options = new DetectorOptions { Device = ComputeDevice.Vulkan, Task = task, ClassCount = classes, KeypointCount = 1 };
            using var session = new YoloDetector(path, options);
            using var reference = new YoloDetector(path, options);
            var input = new Tensor(1, 3, size, size);
            var held = session.PredictRaw(input)[0];
            var saved = held.Data.ToArray();
            for (int frame = 0; frame < 6; frame++)
            {
                int w = frame % 2 == 0 ? 17 : 27, h = frame % 3 == 0 ? 17 : 23, stride = w * 3 + 5;
                bool bgr = frame % 2 == 1;
                byte[] pixels = new byte[(h - 1) * stride + w * 3];
                new Random(492 + frame).NextBytes(pixels);
                float threshold = frame == 3 ? 1 : .4f;
                var (tensor, transform) = ImagePreprocessor.Letterbox(pixels, w, h, size, size, bgr, stride);
                var expected = VisionDecoder.Decode(reference.PredictRaw(tensor), transform, options with { Confidence = threshold });
                var actual = session.Predict(pixels, w, h, threshold, bgr, stride);
                if (actual.Count != expected.Count || threshold < 1 && actual.Count != 2) throw new Exception("Dense NMS changed.");
                for (int i = 0; i < actual.Count; i++)
                {
                    var a = actual[i]; var e = expected[i];
                    if (a.Box != e.Box || !a.Keypoints.SequenceEqual(e.Keypoints) || e.Mask is not null &&
                        (a.Mask is null || !a.Mask.Probabilities.AsSpan().SequenceEqual(e.Mask.Probabilities)))
                        throw new Exception("Dense class selection changed output or lost payload.");
                }
                if (frame == 2)
                {
                    try { session.Predict(pixels.AsSpan(1), w, h, bgr, stride); throw new Exception("Short image accepted during replay."); }
                    catch (ArgumentException) { }
                }
            }
            if (Environment.GetEnvironmentVariable("SIMDYOLO_VULKAN_REPLAY") != "0" && session.ReplayedFrames < 3)
                throw new Exception("Dense image graph was not replayed.");
            var next = session.PredictRaw(input)[0];
            if (!held.Data.AsSpan().SequenceEqual(saved) || !next.Data.AsSpan().SequenceEqual(saved) || next.Shape[1] != fields)
                throw new Exception("Reduced image head leaked into raw output.");
        }
    }

    private static void CheckLetterbox()
    {
        var random = new Random(403);
        foreach (var (width, height, tw, th) in new[]
        {
            (1, 3, 80, 64), (2, 1, 65, 33), (17, 9, 17, 9), (127, 113, 127, 113),
            (19, 1, 19, 17), (31, 257, 64, 64), (173, 109, 129, 95), (159, 107, 257, 163)
        })
        foreach (bool bgr in new[] { false, true })
        {
            int stride = width * 3 + (bgr ? 7 : 0);
            var pixels = new byte[stride * (height - 1) + width * 3];
            random.NextBytes(pixels);
            var (input, transform) = ImagePreprocessor.Letterbox(pixels, width, height, tw, th, bgr, stride);
            float gain = MathF.Min((float)tw / width, (float)th / height);
            int rw = Math.Clamp((int)MathF.Round(width * gain), 1, tw);
            int rh = Math.Clamp((int)MathF.Round(height * gain), 1, th);
            int px = (tw - rw) / 2, py = (th - rh) / 2;
            if (transform != new Letterbox(width, height, tw, th, (float)rw / width, (float)rh / height, px, py))
                throw new Exception("Letterbox transform changed.");
            for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++)
            for (int c = 0; c < 3; c++)
            {
                float expected = 114f / 255f;
                if (x >= px && x < px + rw && y >= py && y < py + rh)
                {
                    float sx = Math.Clamp((x - px + .5f) * width / rw - .5f, 0, width - 1);
                    float sy = Math.Clamp((y - py + .5f) * height / rh - .5f, 0, height - 1);
                    int lx = (int)sx, ly = (int)sy, rx = Math.Min(lx + 1, width - 1), ry = Math.Min(ly + 1, height - 1);
                    float fx = sx - lx, fy = sy - ly;
                    int component = bgr ? 2 - c : c;
                    int left = lx * 3 + component, right = rx * 3 + component;
                    float top = pixels[ly * stride + left] * (1 - fx) + pixels[ly * stride + right] * fx;
                    float bottom = pixels[ry * stride + left] * (1 - fx) + pixels[ry * stride + right] * fx;
                    expected = (top * (1 - fy) + bottom * fy) / 255f;
                }
                if (input.Data[(c * th + y) * tw + x] != expected)
                    throw new Exception($"Unexpected value at {x},{y} channel {c} for {width}x{height}.");
            }
        }
    }

    private static void CheckPredictionModes(ComputeDevice device)
    {
        foreach (string model in new[] { "yolo26n-seg", "yolo26n-pose", "yolov8n-seg", "yolov8n-pose" })
        {
            const int size = 96;
            var options = new DetectorOptions { Device = device, CpuThreads = 1, Width = size, Height = size, Confidence = 0, MaxDetections = 5 };
            using var session = new YoloDetector($"models/pt/{model}.pt", options);
            var pixels = new byte[size * size * 3];
            new Random(954).NextBytes(pixels);
            var (input, _) = ImagePreprocessor.Letterbox(pixels, size, size, size, size);
            var raw = session.PredictRaw(input);
            var held = raw.Select(t => t.Data.ToArray()).ToArray();
            var expected = session.Predict(pixels, size, size);
            if (expected.Count == 0) throw new Exception("Expected nonempty fixture.");
            for (int repeat = 0; repeat < 3; repeat++)
            {
                var actual = session.Detect(pixels, size, size);
                if (actual.Count != expected.Count) throw new Exception("Detect returned a different number of boxes.");
                for (int i = 0; i < actual.Count; i++)
                {
                    var a = actual[i]; var e = expected[i].Box;
                    if (a.ClassId != e.ClassId || Math.Abs(a.Confidence - e.Confidence) > 1e-5 ||
                        Math.Abs(a.X - e.X) > .002 || Math.Abs(a.Y - e.Y) > .002 ||
                        Math.Abs(a.Width - e.Width) > .002 || Math.Abs(a.Height - e.Height) > .002)
                        throw new Exception($"{device} {model} box {i} changed.");
                }
            }
            var full = session.Predict(pixels, size, size);
            if (full.Count != expected.Count || full.Any(x => session.Task == YoloTask.Segmentation ? x.Mask is null : x.Keypoints.Count == 0))
                throw new Exception("Full prediction lost segmentation or pose outputs after Detect.");
            session.Detect(pixels, size, size);
            var nextRaw = session.PredictRaw(input);
            if (nextRaw.Length != raw.Length) throw new Exception("Raw output count changed.");
            for (int i = 0; i < raw.Length; i++)
                if (!raw[i].Data.AsSpan().SequenceEqual(held[i]) || !nextRaw[i].Shape.AsSpan().SequenceEqual(raw[i].Shape))
                    throw new Exception("Switching prediction mode lost the original raw output shape or ownership.");
        }
    }

    private static void CheckResizeAdd(ComputeDevice device)
    {
        var operation = typeof(TensorOps).GetMethod("AddNearest", BindingFlags.Static | BindingFlags.NonPublic)!;
        using var gpu = device == ComputeDevice.Vulkan ? new VulkanBackend() : null;
        foreach (int scale in new[] { 2, 4 })
        {
            int h = 3 * scale, w = 5 * scale;
            var target = new Tensor(2, 3, h, w);
            var feature = new Tensor(2, 3, 3, 5);
            for (int i = 0; i < target.Length; i++) target.Data[i] = MathF.Sin(i);
            for (int i = 0; i < feature.Length; i++) feature.Data[i] = MathF.Cos(i);
            var expected = TensorOps.Arithmetic(target, TensorOps.ResizeNearest(feature, h, w), 10);
            void Check(Tensor a, Tensor b)
            {
                var actual = (Tensor)operation.Invoke(null, [a, b, h, w])!;
                if (!actual.Shape.AsSpan().SequenceEqual(expected.Shape) || !actual.Data.AsSpan().SequenceEqual(expected.Data))
                    throw new Exception("Fused resize/add changed the result.");
            }
            if (gpu is null) Check(target, feature);
            else GpuTopKTests.WithFrame(gpu, () => Check(GpuTopKTests.DeviceTensor(gpu, target.Data, target.Shape, 3),
                                                        GpuTopKTests.DeviceTensor(gpu, feature.Data, feature.Shape, 7)));
        }
    }
}
