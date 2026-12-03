"""抽取武汉全景街景，用训练好的 SegFormer 生成原图与叠加图的对照。"""

import argparse
import os
from pathlib import Path
import random
import re

from PIL import Image

from .checkpoint import load_checkpoint
from .labels import FIVE_CLASSES, label_scheme_from_checkpoint
from .model import model_from_checkpoint, resolve_device
from .predict import predict_class_ids

PANORAMA_ROOT = Path("data/panoramas")
PANORAMA_SUFFIX = "_panorama.jpg"
PANORAMA_SIZE = (2048, 1024)  # Pillow 使用宽、高顺序。
DEFAULT_CHECKPOINTS = {
    5: Path("runs/cityscapes_b0/best.pt"),
    19: Path("runs/cityscapes_b0_19/best.pt"),
}
DEFAULT_OUTPUT_DIR = Path("runs/figs")


def select_image(data_root, panoid):
    """指定 ID 时定位文件，省略 ID 时等概率抽取一张 JPG。"""
    if not data_root.is_dir():
        raise FileNotFoundError(f"Panorama directory not found: {data_root}")
    if panoid is not None:
        if re.fullmatch(r"[A-Za-z0-9_-]+", panoid) is None:
            raise ValueError("Pass the bare panoid without the filename suffix or a directory.")
        image_path = data_root / f"{panoid}{PANORAMA_SUFFIX}"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        return image_path

    # 依次读目录。第 n 个候选以 1/n 概率替换当前样本，无需保留完整列表。
    selected = None
    count = 0
    with os.scandir(data_root) as entries:
        for entry in entries:
            if entry.name.lower().endswith(PANORAMA_SUFFIX) and entry.is_file():
                count += 1
                if random.randrange(count) == 0:
                    selected = Path(entry.path)
    if selected is None:
        raise FileNotFoundError(f"No *{PANORAMA_SUFFIX} files in {data_root}")
    return selected


def blend_prediction(original, class_ids, label_scheme=FIVE_CLASSES):
    """把对应类别的颜色掩膜与原图等权混合。"""
    color_mask = Image.fromarray(label_scheme.colors[class_ids])
    overlay = Image.blend(original, color_mask, alpha=0.5)
    return overlay


def build_comparison(original, overlay):
    """上下拼接原图和叠加图，保留每个面板的原始像素。"""
    width, height = original.size
    canvas_height = 2 * height
    comparison = Image.new("RGB", (width, canvas_height))
    comparison.paste(original, (0, 0))
    comparison.paste(overlay, (0, height))
    return comparison


def preview_comparison(original, overlay, filename, label_scheme=FIVE_CLASSES):
    """用原图像素坐标展示两个面板，在右侧列出对应的掩膜颜色。"""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    figure = plt.figure(figsize=(11.5, 8.5), layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=(5, 1.15))
    original_axis = figure.add_subplot(grid[0, 0])
    overlay_axis = figure.add_subplot(grid[1, 0])
    legend_axis = figure.add_subplot(grid[:, 1])
    figure.suptitle(f"Street Scene Segmentation\n{filename}")
    panels = (
        (original_axis, original, "Original Panorama"),
        (overlay_axis, overlay, "Semantic Segmentation (50% Overlay)"),
    )

    # 左上角为 (0, 0)。两张图均使用原图尺寸，缩放窗口时可用工具栏查看细节。
    for axis, image, title in panels:
        axis.imshow(image, origin="upper", interpolation="nearest")
        axis.set_title(title)
        axis.set_xlabel("X (pixels)")
        axis.set_ylabel("Y (pixels)")

    # 使用掩膜的原始调色板。叠加图中的同一类别因底图不同会呈现不同深浅。
    handles = []
    for class_name, rgb_color in zip(label_scheme.names, label_scheme.colors):
        color = rgb_color / 255.0
        entry = Patch(facecolor=color, label=class_name.title())
        handles.append(entry)
    legend_axis.set_axis_off()
    legend_axis.legend(handles=handles, title="Mask Classes", loc="center left", frameon=False)

    try:
        plt.show(block=True)
    finally:
        plt.close(figure)


def main():
    """解析参数，调用已有模型推理，并按所选模式保存或打开桌面预览。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panoid", help="Panorama ID. Omit it to sample one image at random.")
    parser.add_argument("--mode", choices=("save", "preview", "both"), default="save")
    parser.add_argument("--data", type=Path, default=PANORAMA_ROOT)
    parser.add_argument("--classes", type=int, choices=(5, 19), help="Select the default checkpoint.")
    parser.add_argument("--checkpoint", type=Path, help="Override the default checkpoint path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    image_path = select_image(args.data, args.panoid)
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    if original.size != PANORAMA_SIZE:
        raise ValueError(f"Expected a 2048×1024 panorama, got {original.size}: {image_path}")

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        requested_classes = args.classes
        if requested_classes is None:
            requested_classes = 5
        checkpoint_path = DEFAULT_CHECKPOINTS[requested_classes]
    checkpoint = load_checkpoint(checkpoint_path)
    label_scheme = label_scheme_from_checkpoint(checkpoint)
    num_classes = len(label_scheme.names)
    if args.classes is not None and args.classes != num_classes:
        parser.error(f"--classes {args.classes} does not match the {num_classes}-class checkpoint.")
    device = resolve_device(args.device)
    model = model_from_checkpoint(checkpoint, device)
    use_amp = device.type == "cuda" and not args.fp32

    # 复用 checkpoint 保存的推理高度，将类别分数还原到全景图像网格。
    class_ids = predict_class_ids(model, original, checkpoint["height"], device, use_amp)
    overlay = blend_prediction(original, class_ids, label_scheme)
    print(f"Panorama: {image_path}", flush=True)
    if args.mode in ("save", "both"):
        comparison = build_comparison(original, overlay)
        args.output.mkdir(parents=True, exist_ok=True)
        suffix = "_segformer"
        if num_classes == 19:
            suffix = "_segformer_19"
        output_path = args.output / f"{image_path.stem}{suffix}.png"
        comparison.save(output_path, format="PNG")
        print(f"Saved: {output_path.resolve()}", flush=True)
    if args.mode in ("preview", "both"):
        preview_comparison(original, overlay, image_path.name, label_scheme)


if __name__ == "__main__":
    main()
