# SegFormer-B0 街景语义分割

在 Cityscapes 上微调 SegFormer-B0，支持建筑、天空、道路、植被、其他五类，以及 Cityscapes 标准 19 类。单图预测可输出类别掩膜、着色图和叠加图。全景模式可显示原图及预测叠加图。

## 安装和数据

使用 Python 3.11。先按 PyTorch 官方说明安装匹配设备的 PyTorch，再执行 `python -m pip install -r requirements.txt`。

从 Cityscapes 官方来源获取 `leftImg8bit_trainvaltest.zip` 和 `gtFine_trainvaltest.zip`，解压到 `data/cityspaces/`。保留 `leftImg8bit/<split>/<city>/` 与 `gtFine/<split>/<city>/` 结构。标注读取 `*_gtFine_labelIds.png`。训练初始化可使用 Hugging Face 的 `nvidia/mit-b0`。

## 训练、验证和推理

```powershell
python -m streetview_segformer inspect-data
python -m streetview_segformer train --pretrained nvidia/mit-b0 --output runs/cityscapes_b0
python -m streetview_segformer train --pretrained nvidia/mit-b0 --classes 19 --train-limit 2975 --output runs/cityscapes_b0_19
python -m streetview_segformer validate --checkpoint runs/cityscapes_b0_19/best.pt
python -m streetview_segformer predict --checkpoint runs/cityscapes_b0_19/best.pt --image ./example.jpg --output runs/predictions
python -m streetview_segformer.panorama --classes 19 --data data/panoramas --mode both
python -m unittest discover -s tests -v
```

全景文件使用 `<panoid>_panorama.jpg` 命名。设置 `--panoid` 可选择样本，`--mode` 支持 `save`、`preview` 和 `both`。

## 验证结果

同一台 RTX 2050 上，两组均微调 25 轮。图像先等比例缩放到高度 384，训练随机裁取 384×512 窗口，验证使用缩放后整图。

| 类别方案 | 训练图像 | 验证图像 | 最佳 mIoU |
| --- | ---: | ---: | ---: |
| 五类 | 1,200 | 500 | 89.39% |
| Cityscapes 标准 19 类 | 2,975 | 500 | 63.97% |

两行的类别定义和训练样本数不同，数字分别用于描述各自实验。MIT 适用于本项目原创代码。仓库提供两份精简推理权重，街景影像与逐图预测在本地管理。权重用于非商业研究或评估，适用 [NVIDIA 上游许可](weights/LICENSE-NVIDIA.txt)与 [Cityscapes 数据条款](https://www.cityscapes-dataset.com/license/)。

## 实验成果

- [完整项目说明](README-full.md)
- [五类与 19 类训练曲线、指标和推理权重](results/README.md)

## 参考资料

- [Xie 等，SegFormer，NeurIPS 2021](https://arxiv.org/abs/2105.15203)
- [NVlabs/SegFormer 官方实现](https://github.com/NVlabs/SegFormer)
- [Hugging Face MiT-B0 预训练骨干](https://huggingface.co/nvidia/mit-b0)
- [Cityscapes 数据集](https://www.cityscapes-dataset.com/)及[官方工具](https://github.com/mcordts/cityscapesScripts)
