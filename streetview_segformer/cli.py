"""集中定义命令行参数，并把输入交给各业务模块。"""

import argparse
import json
from pathlib import Path

from .checkpoint import load_checkpoint, write_json
from .data import CityscapesDataset, DATA_ROOT, data_path, inspect_split, make_loader, require_split
from .evaluate import evaluate
from .labels import get_label_scheme, label_scheme_from_checkpoint
from .model import model_from_checkpoint, resolve_device
from .predict import predict_image
from .train import run_training

DEFAULT_CONFIG = Path("configs/cityscapes_b0.json")
TRAIN_KEYS = (
    "data", "pretrained", "device", "fp32", "height", "crop_width", "num_classes",
    "train_limit", "val_limit", "batch", "epochs", "workers", "lr", "seed",
)


def positive_int(value):
    """argparse 类型，用于要求大于零的计数或尺寸。"""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def nonnegative_int(value):
    """DataLoader 允许使用零个子进程。"""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer.")
    return number


def training_config(args):
    """读取版本化配置，并应用本次命令显式设置的覆盖值。"""
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config.setdefault("num_classes", 5)
    if set(config) != set(TRAIN_KEYS):
        raise ValueError(f"Training config must contain these fields: {TRAIN_KEYS}")
    for key in TRAIN_KEYS:
        override = getattr(args, key)
        if override is not None:
            config[key] = override
    for key in ("height", "crop_width", "batch", "epochs"):
        positive_int(config[key])
    for key in ("train_limit", "val_limit"):
        if config[key] is not None:
            positive_int(config[key])
    nonnegative_int(config["workers"])
    if config["lr"] <= 0:
        raise ValueError("Learning rate must be positive.")
    get_label_scheme(config["num_classes"])
    config["data"] = str(data_path(config["data"]))
    return config


def train_command(args):
    """运行训练或单独的定步数基准。"""
    config = training_config(args)
    run_training(config, args.output, args.resume, args.max_steps, args.stop_after_epoch)


def inspect_command(args):
    """只检查 train 与 val 的目录清单，不加载模型。"""
    root = data_path(args.data)
    reports = {}
    incomplete = False
    for split in ("train", "val"):
        _, report = inspect_split(root, split)
        reports[split] = report
        if report["paired"] != report["expected"] or report["missing_masks"] or report["missing_images"]:
            incomplete = True
    print(json.dumps(reports, indent=2))
    if incomplete:
        raise SystemExit(1)


def validate_command(args):
    """用 checkpoint 中的训练高度，在完整验证集上计算指标。"""
    pairs = require_split(data_path(args.data), "val")
    checkpoint = load_checkpoint(args.checkpoint)
    device = resolve_device(args.device)
    use_cuda = device.type == "cuda"
    use_amp = use_cuda and not args.fp32
    model = model_from_checkpoint(checkpoint, device)
    label_scheme = label_scheme_from_checkpoint(checkpoint)
    dataset = CityscapesDataset(
        pairs, checkpoint["height"], limit=args.val_limit, seed=args.seed, label_scheme=label_scheme,
    )
    loader = make_loader(dataset, 1, args.workers, use_cuda)
    metrics = evaluate(model, loader, device, use_amp, label_scheme)
    if args.metrics_output is not None:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.metrics_output, metrics)
    print(json.dumps(metrics, indent=2))


def predict_command(args):
    """从现有权重恢复 SegFormer 并输出单图预测。"""
    checkpoint = load_checkpoint(args.checkpoint)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.fp32
    model = model_from_checkpoint(checkpoint, device)
    label_scheme = label_scheme_from_checkpoint(checkpoint)
    predict_image(
        model, args.image, args.output, checkpoint["height"], device, use_amp, label_scheme,
    )
    print(f"Wrote class IDs, RGB mask and overlay to {args.output}")


def build_parser():
    """生成跨 Windows 和其他系统通用的子命令。"""
    parser = argparse.ArgumentParser(description="Cityscapes SegFormer-B0 (5 or 19 classes)")
    commands = parser.add_subparsers(required=True)

    inspect = commands.add_parser("inspect-data", help="Check Cityscapes train/val file pairs.")
    inspect.add_argument("--data", default=DATA_ROOT)
    inspect.set_defaults(handler=inspect_command)

    train = commands.add_parser("train", help="Fine-tune SegFormer-B0.")
    train.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--data")
    train.add_argument("--pretrained")
    train.add_argument("--classes", dest="num_classes", type=int, choices=(5, 19))
    train.add_argument("--device")
    train.add_argument("--fp32", action="store_true", default=None)
    train.add_argument("--height", type=positive_int)
    train.add_argument("--crop-width", type=positive_int)
    train.add_argument("--train-limit", type=positive_int)
    train.add_argument("--val-limit", type=positive_int)
    train.add_argument("--batch", type=positive_int)
    train.add_argument("--epochs", type=positive_int)
    train.add_argument("--workers", type=nonnegative_int)
    train.add_argument("--lr", type=float)
    train.add_argument("--seed", type=int)
    train.add_argument("--max-steps", type=positive_int, help="Run a short benchmark in one epoch.")
    train.add_argument("--resume", action="store_true", help="Resume from output/last.pt.")
    train.add_argument("--stop-after-epoch", type=positive_int, help="Save and stop after a planned epoch.")
    train.set_defaults(handler=train_command)

    validate = commands.add_parser("validate", help="Evaluate a checkpoint.")
    validate.add_argument("--data", default=DATA_ROOT)
    validate.add_argument("--checkpoint", type=Path, required=True)
    validate.add_argument("--device", default="cuda")
    validate.add_argument("--fp32", action="store_true")
    validate.add_argument("--workers", type=nonnegative_int, default=2)
    validate.add_argument("--val-limit", type=positive_int)
    validate.add_argument("--seed", type=int, default=42)
    validate.add_argument("--metrics-output", type=Path)
    validate.set_defaults(handler=validate_command)

    predict = commands.add_parser("predict", help="Predict an image from a checkpoint.")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="cuda")
    predict.add_argument("--fp32", action="store_true")
    predict.set_defaults(handler=predict_command)
    return parser


def main():
    """解析命令并调用对应的入口。"""
    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)
