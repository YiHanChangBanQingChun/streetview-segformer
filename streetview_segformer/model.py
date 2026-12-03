"""构建 SegFormer，恢复模型结构，并把低分辨率 logits 对齐到像素网格。"""

from pathlib import Path

import torch
from torch.nn import functional as F

from .labels import FIVE_CLASSES, label_scheme_from_checkpoint

LOCAL_WEIGHTS = "data/pretrained/mit-b0"


def resolve_device(device_name):
    """检查 CUDA 是否可用，在训练开始前报告环境问题。"""
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    return device


def create_model(pretrained, label_scheme=FIVE_CLASSES):
    """加载 MiT-B0 骨干，初始化所选类别数的 SegFormer 解码头。"""
    # 延迟导入 Transformers，减轻 Windows DataLoader 启动时的导入开销。
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    id_to_label = {}
    label_to_id = {}
    for class_id, class_name in enumerate(label_scheme.names):
        id_to_label[class_id] = class_name
        label_to_id[class_name] = class_id
    if pretrained == "scratch":
        config = SegformerConfig(
            num_labels=len(label_scheme.names), id2label=id_to_label, label2id=label_to_id,
        )
        model = SegformerForSemanticSegmentation(config)
    else:
        weights_path = Path(LOCAL_WEIGHTS)
        if pretrained == LOCAL_WEIGHTS and not weights_path.is_dir():
            pretrained = "nvidia/mit-b0"
        model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained, num_labels=len(label_scheme.names),
            id2label=id_to_label, label2id=label_to_id,
        )
    return model


def model_from_checkpoint(checkpoint, device):
    """依据 checkpoint 的结构和模型参数恢复实例，无需再联网。"""
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    label_scheme = label_scheme_from_checkpoint(checkpoint)
    config = SegformerConfig.from_dict(checkpoint["config"])
    if config.num_labels != len(label_scheme.names):
        raise ValueError("Checkpoint model head does not match its class list.")
    model = SegformerForSemanticSegmentation(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    return model


def pixel_logits(model, pixel_values, output_size):
    """把解码器的 logits 上采样到标签或原图尺寸，再计算分类。"""
    output = model(pixel_values=pixel_values)
    logits = output.logits.float()
    # 上采样保持 FP32，随后由损失或 argmax 读取每像素的类别分数。
    logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
    return logits
