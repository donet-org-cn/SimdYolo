# SimdYolo

[简体中文](README.md) · English · [NuGet](https://www.nuget.org/packages/SimdYolo/) · [Releases](https://github.com/donet-org-cn/SimdYolo/releases)

**A pure C# library for YOLO inference and detection-head fine-tuning on .NET 10.** Load supported PyTorch weights and ONNX models directly, run inference with CPU SIMD, or select Vulkan or Metal for GPU acceleration. The inference and training libraries run without Python, PyTorch, or ONNX Runtime.

## Features

| Feature | Supported use |
| --- | --- |
| Image inference | Object detection, instance segmentation, and pose estimation. One C# API accepts RGB24 or BGR24 pixels and returns boxes, masks, or keypoints. |
| Models | Complete `.pt` / `.pth` model weights, ONNX models using supported operators, and `.sytrain` checkpoints. Selected models from YOLOv8, v9, v10, YOLO11, and YOLO26 have been validated. |
| Inference backends | FP32 by default. The CPU backend uses SIMD. Vulkan requires a compatible graphics driver and loader. Metal is available on macOS. |
| Training and export | `SimdYolo.Training` fine-tunes detection heads with the backbone and feature pyramid frozen. It supports validation, early stopping, saving checkpoints, and resuming training. Supported PT and SYTRAIN models can be exported to ONNX. |
| Web demo | A local ASP.NET Core app for image inference, person and vehicle cutouts, background removal, box annotation, and fine-tuning. |

[Models and licenses](models/README.md) · [Inference API and compatibility](docs/inference.md) · [Training guide](docs/training.md) · [Export and model workflows](docs/model-workflows.md)

## Quick start

### Run the local web demo

Install the .NET 10 SDK and Git LFS, then run these commands.

~~~sh
git clone https://github.com/donet-org-cn/SimdYolo.git
cd SimdYolo
git lfs pull
dotnet run --project examples/SimdYolo.Web -c Release
~~~

Open [http://127.0.0.1:5188](http://127.0.0.1:5188), select a model and a CPU or available GPU backend, then upload a JPG or PNG. Use the built-in person and vehicle sample to try instance segmentation and download a transparent PNG.

![SimdYolo web inference demo](artifacts/validation/0.11.2/web/web-inference.png)

### Run inference in a C# project

~~~sh
dotnet new console -f net10.0 -o SimdYoloDemo
cd SimdYoloDemo
dotnet add package SimdYolo --version 0.11.8
~~~

Save the weights as `yolov8n.pt` in the project directory, then replace `Program.cs` with the example below. [Download YOLOv8n weights](https://media.githubusercontent.com/media/donet-org-cn/SimdYolo/v0.11.8/models/pt/yolov8n.pt)

~~~csharp
using SimdYolo;

if (args.Length != 3)
{
    Console.WriteLine("Usage: dotnet run -- <image.rgb> <width> <height>");
    return;
}

byte[] rgb24 = File.ReadAllBytes(args[0]);
int width = int.Parse(args[1]);
int height = int.Parse(args[2]);

using var detector = new YoloDetector("yolov8n.pt", new DetectorOptions
{
    Device = ComputeDevice.Cpu
});

foreach (var instance in detector.Predict(rgb24, width, height))
{
    var box = instance.Box;
    Console.WriteLine($"{detector.ClassNames[box.ClassId]}: {box.Confidence:P1}");
}
~~~

Use your image library to decode a picture to tightly packed RGB24 bytes in R, G, B order and save it as `image.rgb`. For a 640×480 image, run `dotnet run -- image.rgb 640 480`. Set the device to `ComputeDevice.Vulkan` to use Vulkan on a compatible system. Reuse one `YoloDetector` for successive frames.

Call `detector.Detect(rgb24, width, height)` when you only need boxes. To fine-tune a detection head, run `dotnet add package SimdYolo.Training --version 0.11.8` and prepare a detection dataset. [Training guide](docs/training.md)

## Performance

### 0.11.8 image detection across YOLO generations

The arrows show **NuGet 0.11.7 → pre-release build of the 0.11.8 inference code**. We ran `Predict` on the same RGB image at 640×640 FP32 with an i7-12700 (eight threads) and an RTX 3060. AVX-512 was off. Median latency and sustained FPS include preprocessing, inference, postprocessing and GPU transfers.

| Model | CPU ms | CPU FPS | Vulkan ms | Vulkan FPS |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n PT | 30.47 → 29.23 | 32.8 → 33.5 | 4.33 → 3.08 | 215.1 → 297.2 |
| YOLOv9t PT | 34.45 → 35.16 | 27.7 → 27.9 | 6.03 → 4.23 | 161.1 → 226.3 |
| YOLOv10n PT | 26.30 → 25.14 | 36.9 → 40.2 | 3.90 → 3.22 | 244.8 → 282.8 |
| YOLO11n PT | 26.32 → 26.84 | 37.2 → 37.7 | 6.09 → 3.52 | 159.7 → 260.5 |
| YOLO26n PT | 28.00 → 25.66 | 35.5 → 37.2 | 4.72 → 3.50 | 200.4 → 265.7 |

The main benchmark ran each version in two separate processes for at least 1.5 seconds and 42 frames per process. Longer CPU runs showed substantial variability, with some models changing direction. The [full report](artifacts/all-model-performance-2026-12-12.md) covers 44 PT and ONNX configurations for detection, segmentation and pose, with longer CPU runs, P95, CPU time, memory and output checks. [0.11.8 release notes](docs/releases/v0.11.8.md) · [Previous YOLO26 comparison](artifacts/inference-performance-2026-12-12.md)

Run `.\tools\benchmark.ps1 -Format pt` or use `-Format onnx` for a quick forward-pass benchmark. The report includes the command for the full image pipeline.

### Published version 0.11.7

Version 0.11.7 was compared with NuGet 0.11.6 on the same Windows system using a Core i7-12700, an RTX 3060, 640×640 FP32 single-frame inputs, and AVX-512 disabled. Median timings are shown from 0.11.6 to 0.11.7. Image timings include preprocessing and postprocessing. Vulkan timings include upload and readback.

| PT model and API | CPU ms | Vulkan ms |
| --- | ---: | ---: |
| YOLO26n-seg · `Detect` boxes | 36.96 → 24.62 | 6.25 → 4.31 |
| YOLO26n-pose · `Detect` boxes | 28.41 → 22.47 | 5.13 → 4.10 |
| YOLO26n-seg · `Predict` with masks | 34.46 → 33.01 | 7.16 → 6.56 |
| YOLOv8n · `Predict` image detection | 25.56 → 24.40 | 4.69 → 4.26 |

Median latency improved in 15 of 16 configurations. The CPU working set for YOLO26n-seg PT box detection fell from 205.3 to 168.1 MiB. The YOLOv8n PT Vulkan `PredictRaw` median increased from 4.02 to 4.08 ms. [0.11.7 release notes](docs/releases/v0.11.7.md) · [Full measurements and output checks](artifacts/inference-performance-2026-12-11.md)

[Historical AVX-512 comparison](docs/releases/v0.11.5.md) · [0.11.4 CPU and Vulkan optimization](artifacts/cpu-gpu-optimization-2026-11-11.md) · [0.11.2 comparison with PyTorch and ONNX Runtime across 11 models](artifacts/runtime-comparison-0.11.2.md) · [Startup and first inference](artifacts/startup-optimization-0.11.3.md) · [Image and mask performance](artifacts/image-pipeline-optimization-0.11.1.md) · [Training performance](artifacts/training-optimization-0.10.1.md)

## Documentation and downloads

[Inference package](https://www.nuget.org/packages/SimdYolo/) · [Training package](https://www.nuget.org/packages/SimdYolo.Training/) · [Latest GitHub Release](https://github.com/donet-org-cn/SimdYolo/releases/latest)

[Documentation index](docs/README.md) · [Web demo guide](examples/SimdYolo.Web/README.md) · [Validation reports](VALIDATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
