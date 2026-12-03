"""用已训练的 checkpoint 生成单幅街景影像的语义掩膜。"""

import numpy as np
from PIL import Image
import torch

from .data import normalize_image, resize_to_height
from .labels import FIVE_CLASSES
from .model import pixel_logits


def predict_class_ids(model, original, height, device, use_amp):
    """预测 RGB 图像，返回对齐到原图网格的 uint8 类别 ID。"""
    model.eval()
    resized = resize_to_height(original, height, Image.Resampling.BILINEAR)
    pixel_values = normalize_image(resized)
    pixel_values = pixel_values.unsqueeze(0).to(device)
    output_size = (original.height, original.width)
    with torch.inference_mode():
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = pixel_logits(model, pixel_values, output_size)
        prediction = logits.argmax(dim=1)[0]

    class_ids = prediction.cpu().numpy().astype(np.uint8)
    return class_ids


def predict_image(model, image_path, output_dir, height, device, use_amp, label_scheme=FIVE_CLASSES):
    """输出和原图同尺寸的类别 ID、彩色掩膜与叠加图。"""
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    class_ids = predict_class_ids(model, original, height, device, use_amp)
    id_image = Image.fromarray(class_ids)
    color_image = Image.fromarray(label_scheme.colors[class_ids])
    overlay = Image.blend(original, color_image, alpha=0.5)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    id_image.save(output_dir / f"{stem}_ids.png")
    color_image.save(output_dir / f"{stem}_colors.png")
    overlay.save(output_dir / f"{stem}_overlay.png")
