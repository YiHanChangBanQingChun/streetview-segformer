# SegFormer-B0 街景语义分割 · 完整说明

[返回项目概览](README.md) · [公开实验成果](results/README.md)

使用 ImageNet 预训练的 MiT-B0 骨干，在 Cityscapes 上微调 SegFormer。默认输出建筑、天空、道路、植被和其他五类。用 `--classes 19` 可训练 Cityscapes 标准 19 类模型。训练默认使用 RTX 2050 上的 CUDA FP16 混合精度。

## 项目结构

```text
streetview_segformer/
├── configs/
│   └── cityscapes_b0.json       # 训练配置
├── streetview_segformer/
│   ├── cli.py                 # 参数、配置与命令入口
│   ├── data.py                # 图像与掩膜配对、预处理与增强
│   ├── labels.py              # 五类标签映射与调色板
│   ├── model.py               # SegFormer-B0 构建与输出对齐
│   ├── train.py               # 训练循环、混合精度和续跑
│   ├── evaluate.py            # 验证循环
│   ├── metrics.py             # 像素混淆矩阵与 IoU
│   ├── checkpoint.py          # 模型、优化器状态与日志保存
│   └── predict.py             # 单图掩膜与叠加图
├── tests/                     # 配对、标签映射和指标测试
├── requirements.txt
└── streetview.py               # 兼容早期单脚本命令
```

以下命令均在 **Win11 PowerShell** 的项目根目录执行。项目现有的 `.venv` 复用 `omniglot-py311` 的 Python 3.11 与 CUDA PyTorch，Transformers 等项目依赖装在自己的虚拟环境中。

```powershell
# 在项目根目录运行
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

如果需要在同一台机器重建环境，用以下命令创建 `.venv` 并安装项目依赖。

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 1. 检查数据

当前机器上的默认数据目录是 `data/cityspaces`。目录保留 Cityscapes 官方的按城市组织方式。训练与验证每张影像都需要同城、同名的原始 `*_gtFine_labelIds.png`。训练使用 2,975 对构成的官方训练集，验证使用 500 对构成的官方验证集。配对检查通过后，实验才从训练集进行固定种子抽样。

```text
data/cityspaces/
├── leftImg8bit/
│   ├── train/<城市>/*_leftImg8bit.png
│   └── val/<城市>/*_leftImg8bit.png
└── gtFine/
    ├── train/<城市>/*_gtFine_labelIds.png
    └── val/<城市>/*_gtFine_labelIds.png
```

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer inspect-data
```

如另存到其他目录，可给数据检查、训练和验证命令加上 `--data './cityspaces'`。重新获取时，所需的官方归档是 `leftImg8bit_trainvaltest.zip` 与 `gtFine_trainvaltest.zip`，也可单独安装 Cityscapes 官方 CLI。 [Cityscapes 下载](https://www.cityscapes-dataset.com/downloads/) · [官方 CLI](https://github.com/mcordts/cityscapesScripts)

| 训练 ID | 输出类别 | 原始 Cityscapes labelId |
| --- | --- | --- |
| 0 | 建筑 | 11 |
| 1 | 天空 | 23 |
| 2 | 道路 | 7 |
| 3 | 植被 | 21 |
| 4 | 其他 | 剩余 15 个标准有效类别，包括人行道、围墙、行人和车辆 |
| 255 | 忽略 | Cityscapes 标准评估忽略的像素，训练损失和验证统计均跳过 |

## 2. 试跑与正式训练

默认配置见 [configs/cityscapes_b0.json](configs/cityscapes_b0.json)。输入先等比例缩放到高 384，训练用 `384×512` 的随机横向裁剪，验证使用高 384 的缩放整图。模型优先读取本地 `data/pretrained/mit-b0`。骨干和新初始化的五类解码头一起微调，解码头使用骨干的 10 倍学习率。

先测真实数据每批耗时。这条命令运行 110 个训练批次，前 10 批预热，验证阶段固定抽取 24 张。日志中的 `benchmark_seconds_per_batch` 用于时间估算，`cuda_peak_reserved_mib` 记录 PyTorch 峰值预留显存。

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer train --output runs\benchmark --max-steps 110 --val-limit 24
```

正式训练默认用固定种子抽取 1,200 张训练图，`batch=2`、25 轮，每轮验证全部 500 张。每次新实验指定一个新的输出目录。可以用 `--epochs`、`--batch`、`--train-limit` 等覆盖配置。需要完整训练集时使用 `--train-limit 2975`。如需降低显存占用，可试 `--height 320 --crop-width 512` 或 `--batch 1`。

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer train --output runs\cityscapes_b0
```

- `best.pt` 保存验证 mIoU 最高的模型。
- `last.pt` 保存最近完成的一轮，包括优化器、学习率调度和混合精度状态。
- `run.json` 和 `samples.json` 记录本次配置和样本清单，`metrics.jsonl` 按轮保存损失、逐类 IoU、混淆矩阵、耗时和显存。

训练中断后，使用相同的配置、参数和输出目录，追加 `--resume` 即可从最近完成的一轮继续。需要事先安排暂停时，可加 `--stop-after-epoch 1` 在第一轮保存后退出，随后去掉该参数再续跑。续跑粒度是一轮，恢复后随机打乱和数据增强的顺序可能与连续运行不同。

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer train --output runs\cityscapes_b0 --resume
```

## 3. 验证与预测

用正式训练的最优模型在官方验证集复测。本节命令使用五类权重，因此报告五类 mIoU 和逐类 IoU。

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer validate --checkpoint runs\cityscapes_b0\best.pt --metrics-output runs\cityscapes_b0\validation.json
```

下面使用一张已存在的 Frankfurt 验证影像。你也可以把 `--image` 换成自己的 PNG 或 JPG。程序输出与原图同尺寸的类别 ID 掩膜、彩色掩膜和原图叠加图，文件名分别以 `_ids.png`、`_colors.png` 和 `_overlay.png` 结尾。可用 `--device cpu` 做单图预测。

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer predict --checkpoint runs\cityscapes_b0\best.pt --image .\data\cityspaces\leftImg8bit\val\frankfurt\frankfurt_000000_000294_leftImg8bit.png --output runs\predictions
```

## 4. 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Win11 实测记录

本机识别到 2,975 对训练样本和 500 对验证样本，PNG 文件头的尺寸与配对一致。用真实数据跑通了两轮小样本训练、中途保存与续跑、独立验证和 2048×1024 单图预测。试跑产物在 `runs/repo_real_smoke`。

RTX 2050 使用默认裁剪、batch 和 FP16 时，预热后的 100 个训练批次平均约 **0.211 秒/批**，首轮完整的 500 张验证约 **60 秒**，峰值预留显存约 **690 MiB**。这次测速的指标文件在 `runs/repo_real_benchmark/metrics.jsonl`。按实测粗算，默认 1,200 张 × 25 轮的训练与逐轮验证约需 **1.3 小时**，另计启动、保存和运行波动。该估计来自一次短基准，正式 25 轮的结果和耗时以实际运行记录为准。

## 5. 全景街景预测

`streetview_segformer.panorama` 默认从 `data/panoramas` 读取影像，沿用 `runs\cityscapes_b0\best.pt`。用 `--panoid` 指定 `<panoid>_panorama.jpg` 的 ID 部分。省略 `--panoid` 时，从目录中的全景 JPG 等概率抽取一张，终端会显示选中的文件。

在 Win11 的项目根目录执行以下命令。预览与导出的上半部分为原图，下半部分为原图和类别颜色各占 50% 的叠加图。每个面板保留 **宽 2048 × 高 1024**，保存的整张对照图是 **2048 × 2048**。Matplotlib 预览顶部显示英文标题与文件名，每个面板都有以左上角为原点的像素坐标轴，可用工具栏缩放和拖动。右侧图例从上到下列出 Building（深灰）、Sky（蓝）、Road（紫）、Vegetation（橄榄绿）、Other（橙黄），色块采用掩膜原色。推理仍按 checkpoint 的输入高度缩放，再将类别分数还原到原图网格。

```powershell
# 在项目根目录运行
# 指定 ID，仅保存
.\.venv\Scripts\python.exe -m streetview_segformer.panorama --panoid YOUR_PANO_ID --mode save

# 随机抽取，仅预览
.\.venv\Scripts\python.exe -m streetview_segformer.panorama --mode preview

# 随机抽取，保存并预览
.\.venv\Scripts\python.exe -m streetview_segformer.panorama --mode both
```

保存时默认写入 `runs\figs\<panoid>_panorama_segformer.png`。需要预览时，请在 Win11 桌面的 PowerShell 中运行命令。Matplotlib 画布关闭后，命令会退出。仅预览不会在 `runs\figs` 中生成文件。也可以用 `--data`、`--checkpoint` 或 `--output` 覆盖默认路径。

## 6. Cityscapes 标准 19 类

两个模式读取同一份 `*_gtFine_labelIds.png`。19 类模式用 Cityscapes 官方的 `trainId` 0–18 训练和输出，用官方调色板显示预测。被忽略的原始像素仍映射到 255。导出的 `_ids.png` 使用 `trainId`，可按下面的顺序读取。

| trainId | 类别 | trainId | 类别 |
| --- | --- | --- | --- |
| 0 | 道路 Road | 10 | 天空 Sky |
| 1 | 人行道 Sidewalk | 11 | 行人 Person |
| 2 | 建筑 Building | 12 | 骑行者 Rider |
| 3 | 墙 Wall | 13 | 小汽车 Car |
| 4 | 围栏 Fence | 14 | 卡车 Truck |
| 5 | 杆 Pole | 15 | 公交车 Bus |
| 6 | 交通灯 Traffic Light | 16 | 列车 Train |
| 7 | 交通标志 Traffic Sign | 17 | 摩托车 Motorcycle |
| 8 | 植被 Vegetation | 18 | 自行车 Bicycle |
| 9 | 地形 Terrain | | |

[Cityscapes 官方标签名称、ID 与颜色](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py)

### 训练、验证与单图预测

在项目根目录运行。示例使用全部 2,975 张训练图，以覆盖公交车、列车等较少出现的类别。与五类实验一样，每轮验证全部 500 张。

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer train --classes 19 --train-limit 2975 --output runs\cityscapes_b0_19
.\.venv\Scripts\python.exe -m streetview_segformer validate --checkpoint runs\cityscapes_b0_19\best.pt --metrics-output runs\cityscapes_b0_19\validation.json
.\.venv\Scripts\python.exe -m streetview_segformer predict --checkpoint runs\cityscapes_b0_19\best.pt --image .\data\cityspaces\leftImg8bit\val\frankfurt\frankfurt_000000_000294_leftImg8bit.png --output runs\predictions_19
```

训练从 ImageNet 预训练的 MiT-B0 骨干初始化，并训练新的 19 类解码头。续跑需沿用同样的参数和目录，在训练命令末尾加 `--resume`。验证和单图预测根据 checkpoint 的类别定义自动选用五类或 19 类。两种模式的 mIoU 统计口径不同，可分别用于同一模式下的实验比较。

### 全景预览

```powershell
.\.venv\Scripts\python.exe -m streetview_segformer.panorama --classes 19 --mode both
```

这条命令读取 `runs\cityscapes_b0_19\best.pt`。画布右侧沿用纵向图例，完整显示 19 种官方类别颜色。上方原图、下方 50% 叠加图及像素坐标轴的布局见第 5 节。19 类导出文件以 `_segformer_19.png` 结尾，便于同一 panoid 的两种结果并存。可加 `--panoid` 选择指定街景，或用 `--checkpoint` 指定其他实验的权重。当同时指定类别数和权重路径时，程序会核对两者是否匹配。
