# Cityscapes 验证曲线与推理权重

基于 MiT-B0 预训练骨干微调 25 轮。训练输入为 384×512 裁块，验证为缩放至高度 384 的整图。

![两套分类方案的验证 mIoU 曲线](validation-miou.png)

| 类别方案 | 训练影像 | 验证影像 | 最佳轮次 | 最佳 mIoU | 推理权重 |
| --- | ---: | ---: | ---: | ---: | --- |
| 五类 | 1,200 | 500 | 25 | 89.39% | [约 14.3 MiB](../weights/segformer-b0-5class.pt) |
| 标准 19 类 | 2,975 | 500 | 23 | 63.97% | [约 14.3 MiB](../weights/segformer-b0-19class.pt) |

两行 mIoU 的类别集合及训练规模不同。对比模型时，应在相同类别和验证协议下重新评估。自行拍摄或有权使用的影像可以用来试跑推理。

```bash
python -m streetview_segformer predict --checkpoint weights/segformer-b0-19class.pt --image ./example.jpg --output runs/example
```

推理文件包含模型参数、类别定义和输入高度。续训需要本地训练保存的完整检查点。[五类日志](cityscapes_b0-metrics.jsonl)与[19 类日志](cityscapes_b0_19-metrics.jsonl)记录了每轮总体和逐类 IoU。

权重仅用于非商业研究或评估。复制或分发须保留 [NVIDIA 许可全文](../weights/LICENSE-NVIDIA.txt)，并遵循 [Cityscapes 条款](https://www.cityscapes-dataset.com/license/)。
