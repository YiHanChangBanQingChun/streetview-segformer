"""保存完整轮次的模型与训练状态，保留旧版推理权重的格式兼容性。"""

import json

import torch


def load_checkpoint(path):
    """在 CPU 上加载张量和基础 Python 数据。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint


def save_checkpoint(path, checkpoint):
    """写入临时文件，再替换正式 checkpoint。"""
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def write_json(path, data):
    """以 UTF-8 写配置或指标文件。"""
    temporary_path = path.with_suffix(".tmp")
    content = json.dumps(data, indent=2, ensure_ascii=False)
    temporary_path.write_text(content + "\n", encoding="utf-8")
    temporary_path.replace(path)


def write_history(path, history):
    """从 checkpoint 中的历史生成日志，避免续跑时重复记录轮次。"""
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        for metrics in history:
            line = json.dumps(metrics)
            output.write(line + "\n")
    temporary_path.replace(path)
