"""累计忽略 void 像素的混淆矩阵，并计算逐类 IoU。"""

import numpy as np

from .labels import FIVE_CLASSES, IGNORE_INDEX


def update_confusion(confusion_matrix, targets, predictions):
    """按真实类别（行）和预测类别（列）累计像素计数。"""
    class_count = confusion_matrix.shape[0]
    valid_pixels = targets != IGNORE_INDEX
    target_ids = targets[valid_pixels]
    predicted_ids = predictions[valid_pixels]
    flat_indices = class_count * target_ids + predicted_ids
    counts = np.bincount(flat_indices, minlength=class_count * class_count)
    counts = counts.reshape(class_count, class_count)
    confusion_matrix += counts


def segmentation_metrics(confusion_matrix, class_names=FIVE_CLASSES.names):
    """用全数据集的交集与并集计算 IoU，再平均有效类别。"""
    class_count = len(class_names)
    if confusion_matrix.shape != (class_count, class_count):
        raise ValueError("The confusion matrix shape must match the class names.")
    intersection = confusion_matrix.diagonal()
    union = confusion_matrix.sum(axis=0) + confusion_matrix.sum(axis=1) - intersection
    per_class_iou = {}
    valid_ious = []
    for class_id, class_name in enumerate(class_names):
        if union[class_id] == 0:
            per_class_iou[class_name] = None
        else:
            iou = float(intersection[class_id] / union[class_id])
            per_class_iou[class_name] = iou
            valid_ious.append(iou)
    if not valid_ious:
        raise ValueError("Validation contains no evaluable pixels.")
    metrics = {
        "miou": float(np.mean(valid_ious)),
        "iou": per_class_iou,
        "confusion": confusion_matrix.tolist(),
    }
    return metrics
