namespace SimdYolo;

/// <summary>实现 Vulkan 帧最终输出的合并下载与主机数组物化。</summary>
public sealed unsafe partial class VulkanBackend
{
    void IDeviceBackend.MaterializeOutputs(Tensor[] outputs) => DownloadFrameOutputs(outputs, outputPool: null);

    // 仅用于图片解码。在设备端保留各锚点的最优类别，框的布局和后续主机 NMS 顺序不变。
    internal bool TryReduceImageClasses(Tensor[] outputs, DetectorOptions options)
    {
        int classes = options.ClassCount;
        if (classes is < 8 or > 4096 || options.OutputLayout is not (OutputLayout.ChannelsFirst or OutputLayout.Auto) ||
            outputs.Length == 0 || outputs[0] is not { Shape: [1, var fields, > 0], Storage: { } source } head ||
            source.Owner != this || source.FrameId != frameId || Tensor.Count(head.Shape) != head.Length ||
            (long)head.Length * sizeof(float) + (long)(source.Offset % 256) > 128L * 1024 * 1024) return false;
        int count = head.Shape[2];
        if (count < 256 || count > 65535 * 256 || fields == count && options.OutputLayout == OutputLayout.Auto) return false;
        long extra = options.Task switch
        {
            YoloTask.Detection when outputs.Length == 1 => 0,
            YoloTask.Segmentation when outputs.Length == 2 && outputs[1].Rank == 4 => outputs[1].Shape[1],
            YoloTask.Pose when outputs.Length == 1 => (long)options.KeypointCount * options.KeypointDimensions,
            _ => -1
        };
        if (extra < 0 || fields != 4 + classes + extra) return false;
        outputs[0] = ((IDeviceBackend)this).Compute(39, [head], [1, 6 + (int)extra, count],
            DeviceOps.Parameters((uint)count, (uint)classes, (uint)extra), count);
        return true;
    }

    /// <summary>把同一帧的设备输出合并到对齐下载区，仅提交一次并为各输出建立独立主机数组。</summary>
    /// <param name="outputs">当前帧的最终输出张量数组。</param>
    /// <param name="outputPool">同步解码返回前归还的主机数组池。</param>
    /// <param name="reduced">图片检测头是否仅保留每个锚点的最佳类别。</param>
    /// <exception cref="InvalidOperationException">输出属于其他后端或已结束的帧，或下载提交失败。</exception>
    /// <exception cref="OverflowException">合并下载区的字节数溢出。</exception>
    /// <remarks>每次推理的公开输出使用独立主机数组；后续帧复用上传/下载区不会改写已返回的数据。</remarks>
    internal void DownloadFrameOutputs(Tensor[] outputs, CpuTensorPool? outputPool, bool reduced = false)
    {
        var pending = new List<(Tensor Tensor, DeviceStorage Storage, ulong Offset)>();
        ulong bytes = 0;
        foreach (var tensor in outputs)
        {
            if (tensor.Storage is not { } storage) continue;
            if (!frameActive || !ReferenceEquals(storage.Owner, this) || storage.FrameId != frameId) throw new InvalidOperationException("Device output belongs to another inference.");
            if (storage.Length == 0) { tensor.AcceptDownloadedData([]); continue; }
            bytes = checked((bytes + 255) & ~255UL);
            pending.Add((tensor, storage, bytes)); bytes = checked(bytes + (ulong)storage.Length * sizeof(float));
        }
        if (pending.Count == 0) return;
        Ensure(staging[2], bytes, true, 8);
        Barrier(4160, 2048, 6144, 4096);
        foreach (var item in pending)
        {
            BufferCopy copy = new() { SourceOffset = item.Storage.Offset, DestinationOffset = item.Offset, Size = (ulong)item.Storage.Length * sizeof(float) };
            Vk.CopyBuffer(command, ((GpuBuffer)item.Storage.Buffer).Buffer, staging[2].Buffer, 1, &copy); commandsRecorded++;
        }
        Barrier(4096, 8192, 4096, 16384);
        bool retainCommand = CanRetainReplay(outputs);
        FlushFrame(retainCommand);
        if (retainCommand) CompleteReplay(outputs, pending, outputPool is not null, reduced);
        foreach (var item in pending)
        {
            float[] values = outputPool?.Rent(item.Storage.Length, clear: false) ?? GC.AllocateUninitializedArray<float>(item.Storage.Length);
            fixed (float* target = values) Buffer.MemoryCopy((byte*)staging[2].Mapped + item.Offset, target, (long)values.Length * sizeof(float), (long)values.Length * sizeof(float));
            item.Tensor.AcceptDownloadedData(values);
        }
    }
}
