"""评估完整验证集或显式选出的验证子集。"""

import numpy as np
import torch

from .labels import FIVE_CLASSES
from .metrics import segmentation_metrics, update_confusion
from .model import pixel_logits


def evaluate(model, loader, device, use_amp, label_scheme=FIVE_CLASSES):
    """逐张整图预测，用全局混淆矩阵汇总各类 IoU。"""
    model.eval()
    class_count = len(label_scheme.names)
    confusion_matrix = np.zeros((class_count, class_count), dtype=np.int64)
    with torch.inference_mode():
        for pixel_values, targets in loader:
            pixel_values = pixel_values.to(device)
            output_size = targets.shape[-2:]
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = pixel_logits(model, pixel_values, output_size)
            predictions = logits.argmax(dim=1)
            update_confusion(confusion_matrix, targets.numpy(), predictions.cpu().numpy())
    metrics = segmentation_metrics(confusion_matrix, label_scheme.names)
    metrics["val_images"] = len(loader.dataset)
    metrics["num_classes"] = class_count
    return metrics
