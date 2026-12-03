"""配对 Cityscapes 影像与掩膜，执行共享的输入预处理和训练增强。"""

from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .labels import FIVE_CLASSES, remap_label_ids

DATA_ROOT = "data/cityspaces"
IMAGE_SUFFIX = "_leftImg8bit.png"
LABEL_SUFFIX = "_gtFine_labelIds.png"
SPLIT_COUNTS = {"train": 2975, "val": 500}
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def index_files(directory, suffix):
    """按城市和统一文件名索引文件，消除影像与标签后缀的差异。"""
    paths = {}
    for path in sorted(directory.glob(f"*/*{suffix}")):
        stem = path.name.removesuffix(suffix)
        key = (path.parent.name, stem)
        paths[key] = path
    return paths


def inspect_split(data_root, split):
    """清点一个划分，返回配对列表和缺失文件样例。"""
    image_root = data_root / "leftImg8bit" / split
    label_root = data_root / "gtFine" / split
    images = index_files(image_root, IMAGE_SUFFIX)
    masks = index_files(label_root, LABEL_SUFFIX)
    missing_labels = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())

    pairs = []
    paired_keys = sorted(images.keys() & masks.keys())
    for key in paired_keys:
        pairs.append((images[key], masks[key]))

    report = {
        "expected": SPLIT_COUNTS[split],
        "images": len(images),
        "masks": len(masks),
        "paired": len(pairs),
        "missing_masks": len(missing_labels),
        "missing_images": len(missing_images),
        "sample_missing_masks": missing_labels[:5],
        "sample_missing_images": missing_images[:5],
    }
    return pairs, report


def require_split(data_root, split):
    """先检查官方划分完整性，再允许后续固定抽样。"""
    pairs, report = inspect_split(data_root, split)
    if report["paired"] != report["expected"] or report["missing_masks"] or report["missing_images"]:
        raise ValueError(f"Incomplete Cityscapes {split} at {data_root}: {report}")
    return pairs


def resize_to_height(image, height, interpolation):
    """等比例缩放输入，保持道路场景的几何形状。"""
    width = round(image.width * height / image.height)
    width = max(1, width)
    resized = image.resize((width, height), interpolation)
    return resized


def normalize_image(image):
    """将 RGB PIL 影像转换为使用 ImageNet 统计量归一化的 CHW 张量。"""
    pixels = np.array(image)
    image_tensor = torch.from_numpy(pixels)
    image_tensor = image_tensor.permute(2, 0, 1).float()
    image_tensor = image_tensor / 255.0
    image_tensor = (image_tensor - IMAGE_MEAN) / IMAGE_STD
    return image_tensor


class CityscapesDataset(Dataset):
    """返回输入图 [3,H,W] 与同坐标的整数掩膜 [H,W]。"""

    def __init__(self, pairs, height, crop_width=None, limit=None, seed=42, label_scheme=FIVE_CLASSES):
        """保存配对清单，可按固定种子选取部分样本。"""
        self.samples = pairs
        if limit is not None and limit < len(pairs):
            sampler = random.Random(seed)
            self.samples = sorted(sampler.sample(pairs, limit))
        self.height = height
        self.crop_width = crop_width
        self.label_scheme = label_scheme

    def __len__(self):
        """返回该实验实际使用的样本数量。"""
        sample_count = len(self.samples)
        return sample_count

    def __getitem__(self, index):
        """读图与掩膜，并对二者同步裁剪和翻转。"""
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as source:
            original_size = source.size
            rgb_image = source.convert("RGB")
            image = resize_to_height(rgb_image, self.height, Image.Resampling.BILINEAR)
        with Image.open(mask_path) as source:
            if source.size != original_size or source.mode not in ("L", "P"):
                raise ValueError(f"Invalid or misaligned labelIds mask: {mask_path}")
            # 标签是整数类别，最近邻插值避免生成新的 ID。
            mask = source.resize(image.size, Image.Resampling.NEAREST)

        if self.crop_width is not None:
            max_left = image.width - self.crop_width
            if max_left < 0:
                raise ValueError(f"Crop width {self.crop_width} exceeds image width {image.width}")
            left = random.randint(0, max_left)
            right = left + self.crop_width
            crop = (left, 0, right, self.height)
            image = image.crop(crop)
            mask = mask.crop(crop)
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        raw_mask = np.asarray(mask)
        class_ids = remap_label_ids(raw_mask, self.label_scheme)
        image_tensor = normalize_image(image)
        target = torch.from_numpy(class_ids.astype(np.int64))
        return image_tensor, target


def make_loader(dataset, batch_size, workers, use_cuda, shuffle=False, seed=42, persistent=False):
    """构建 DataLoader，并在多轮训练时复用 Windows 工作进程。"""
    generator = torch.Generator()
    generator.manual_seed(seed)
    keep_workers = persistent and workers > 0
    loader = DataLoader(
        dataset, batch_size=batch_size, num_workers=workers, shuffle=shuffle,
        generator=generator, pin_memory=use_cuda, persistent_workers=keep_workers,
    )
    return loader


def sample_manifest(dataset, data_root):
    """记录样本相对路径，用于复现实验与检查续跑数据是否一致。"""
    paths = []
    for image_path, _ in dataset.samples:
        relative = image_path.relative_to(data_root)
        paths.append(relative.as_posix())
    return paths


def data_path(value):
    """兼容早期项目目录拼写，同时优先使用当前实际目录。"""
    path = Path(value)
    if path == Path(DATA_ROOT) and not path.exists():
        legacy_path = Path("data/cityscapes")
        if legacy_path.is_dir():
            path = legacy_path
    return path
