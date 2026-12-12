# SimdYolo

简体中文 · [English](README.en.md) · [NuGet](https://www.nuget.org/packages/SimdYolo/) · [Releases](https://github.com/donet-org-cn/SimdYolo/releases)

**面向 .NET 10 的纯 C# YOLO 推理与检测头微调库。** 直接加载受支持的 PyTorch 权重和 ONNX 模型，在 CPU 上使用 SIMD，也可选择 Vulkan 或 Metal 进行 GPU 推理。推理和训练核心无需 Python、PyTorch 或 ONNX Runtime。

## 功能

| 功能 | 支持范围 |
| --- | --- |
| 图片推理 | 目标检测、实例分割、姿态估计。统一的 C# API 接受 RGB24 或 BGR24 像素，返回检测框、掩码或关键点。 |
| 模型 | 支持完整模型权重 `.pt` / `.pth`、受支持算子的 ONNX 和训练检查点 `.sytrain`。已验证 YOLOv8、v9、v10、YOLO11 和 YOLO26 的指定模型。 |
| 推理后端 | 默认 FP32。CPU 使用 SIMD，Vulkan 需要兼容的显卡驱动与 Vulkan loader，Metal 用于 macOS。 |
| 训练与导出 | `SimdYolo.Training` 支持冻结骨干和特征金字塔后的检测头微调，可验证、早停、保存与恢复。受支持的 PT 和 SYTRAIN 模型可导出为 ONNX。 |
| 网页示例 | 本地 ASP.NET Core 应用，支持图片推理、人物与车辆分离、背景去除、检测框标注和微调。 |

[模型与许可证](models/README.md) · [推理 API 与兼容范围](docs/inference.md) · [训练指南](docs/training.md) · [导出与模型工作流](docs/model-workflows.md)

## 快速上手

### 运行本地网页

安装 .NET 10 SDK 和 Git LFS 后运行：

~~~sh
git clone https://github.com/donet-org-cn/SimdYolo.git
cd SimdYolo
git lfs pull
dotnet run --project examples/SimdYolo.Web -c Release
~~~

打开 [http://127.0.0.1:5188](http://127.0.0.1:5188)，选择模型和 CPU 或可用的 GPU 后端，上传 JPG 或 PNG。点击「人物 / 车辆示例」可用内置照片试用实例分割并下载透明 PNG。

![SimdYolo 网页推理示例](artifacts/validation/0.11.2/web/web-inference.png)

### 在 C# 项目中推理

~~~sh
dotnet new console -f net10.0 -o SimdYoloDemo
cd SimdYoloDemo
dotnet add package SimdYolo --version 0.11.8
~~~

将权重保存为项目目录里的 `yolov8n.pt`，然后用下方示例替换 `Program.cs`。[下载 YOLOv8n 权重](https://media.githubusercontent.com/media/donet-org-cn/SimdYolo/v0.11.8/models/pt/yolov8n.pt)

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

用图像库将图片解码为紧密排列的 RGB24 字节，每个像素三个字节，按 R、G、B 顺序保存为 `image.rgb`。例如原图为 640×480 时，运行 `dotnet run -- image.rgb 640 480`。将设备设为 `ComputeDevice.Vulkan` 可在支持的设备上启用 Vulkan。处理连续帧时可复用同一个 `YoloDetector`。

只需要检测框时可调用 `detector.Detect(rgb24, width, height)`。微调检测头可安装 `dotnet add package SimdYolo.Training --version 0.11.8` 并准备检测数据集。 [训练指南](docs/training.md)

## 性能

### 0.11.8 多代 YOLO 图片检测

箭头表示 **NuGet 0.11.7 → 0.11.8 发布前构建**。在 i7-12700（8 线程）与 RTX 3060 上用同一张 RGB 图片测试 `Predict`，输入为 640×640、FP32，关闭 AVX-512。单帧耗时中位数和持续帧率覆盖预处理、推理、后处理及 GPU 数据传输。

| 模型 | CPU ms | CPU FPS | Vulkan ms | Vulkan FPS |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n PT | 30.47 → 29.23 | 32.8 → 33.5 | 4.33 → 3.08 | 215.1 → 297.2 |
| YOLOv9t PT | 34.45 → 35.16 | 27.7 → 27.9 | 6.03 → 4.23 | 161.1 → 226.3 |
| YOLOv10n PT | 26.30 → 25.14 | 36.9 → 40.2 | 3.90 → 3.22 | 244.8 → 282.8 |
| YOLO11n PT | 26.32 → 26.84 | 37.2 → 37.7 | 6.09 → 3.52 | 159.7 → 260.5 |
| YOLO26n PT | 28.00 → 25.66 | 35.5 → 37.2 | 4.72 → 3.50 | 200.4 → 265.7 |

表中为主测试结果，每个版本各测两个独立进程，每个进程至少测 1.5 秒、42 帧。CPU 加测出现较大波动，部分模型的耗时变化方向也有不同。[全模型性能报告](artifacts/all-model-performance-2026-12-12.md) 列出 44 组 PT 和 ONNX 结果，涵盖检测、分割、姿态、加测、P95、CPU 时间、内存和输出核验。[0.11.8 中英文发布说明](docs/releases/v0.11.8.md) · [上一轮 YOLO26 对照](artifacts/inference-performance-2026-12-12.md)

用 `.\tools\benchmark.ps1 -Format pt` 快测模型前向，ONNX 使用 `-Format onnx`。复测完整图片流程请使用报告中的命令。

### 已发布的 0.11.7

0.11.7 与 NuGet 0.11.6 在同一台 Windows 主机对照，使用 Core i7-12700、RTX 3060 和 640×640 FP32 单帧输入，AVX-512 关闭。表格为中位耗时，箭头方向为 0.11.6 → 0.11.7。图片耗时包含预处理和后处理，Vulkan 耗时包含上传和回读。

| PT 模型与接口 | CPU ms | Vulkan ms |
| --- | ---: | ---: |
| YOLO26n-seg · `Detect` 只取框 | 36.96 → 24.62 | 6.25 → 4.31 |
| YOLO26n-pose · `Detect` 只取框 | 28.41 → 22.47 | 5.13 → 4.10 |
| YOLO26n-seg · `Predict` 含掩码 | 34.46 → 33.01 | 7.16 → 6.56 |
| YOLOv8n · `Predict` 图片检测 | 25.56 → 24.40 | 4.69 → 4.26 |

16 组场景中有 15 组的中位耗时下降。YOLO26n-seg PT 只取框时 CPU 工作集从 205.3 降至 168.1 MiB。YOLOv8n PT 的 Vulkan `PredictRaw` 中位耗时从 4.02 增至 4.08 ms。 [0.11.7 中英文发布说明](docs/releases/v0.11.7.md) · [完整性能与输出对照](artifacts/inference-performance-2026-12-11.md)

[历史 AVX-512 对照](docs/releases/v0.11.5.md) · [0.11.4 CPU / Vulkan 优化](artifacts/cpu-gpu-optimization-2026-11-11.md) · [0.11.2 的 11 模型 PyTorch / ONNX Runtime 对照](artifacts/runtime-comparison-0.11.2.md) · [加载与首帧性能](artifacts/startup-optimization-0.11.3.md) · [图片与掩码性能](artifacts/image-pipeline-optimization-0.11.1.md) · [训练性能](artifacts/training-optimization-0.10.1.md)

## 文档与下载

[NuGet 推理包](https://www.nuget.org/packages/SimdYolo/) · [NuGet 训练包](https://www.nuget.org/packages/SimdYolo.Training/) · [最新 GitHub Release](https://github.com/donet-org-cn/SimdYolo/releases/latest)

[文档导航](docs/README.md) · [网页示例说明](examples/SimdYolo.Web/README.md) · [验证记录](VALIDATION.md) · [第三方说明](THIRD_PARTY_NOTICES.md)
