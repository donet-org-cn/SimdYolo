using SimdYolo;
using System.Reflection;

internal static class ImageInferenceTests
{
    internal static void Run(Action<string, Action> test, bool vulkan)
    {
        test("RGB24 SIMD letterbox matches independent scalar sampling including tightly bounded rows", CheckLetterbox);
        foreach (var device in vulkan ? new[] { ComputeDevice.Cpu, ComputeDevice.Vulkan } : [ComputeDevice.Cpu])
        {
            test($"Alternating PT box and full output on {device}", () => CheckPredictionModes(device));
            test($"Nearest resize and residual add on {device}", () => CheckResizeAdd(device));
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
