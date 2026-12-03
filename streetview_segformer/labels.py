"""定义项目五类和 Cityscapes 标准 19 类的标签映射与可视化颜色。"""

import numpy as np

IGNORE_INDEX = 255

# 按 Cityscapes 官方 trainId 0–18 排列，每行是原始 labelId、类名和 RGB。
CITYSCAPES_LABELS = (
    (7, "road", (128, 64, 128)),
    (8, "sidewalk", (244, 35, 232)),
    (11, "building", (70, 70, 70)),
    (12, "wall", (102, 102, 156)),
    (13, "fence", (190, 153, 153)),
    (17, "pole", (153, 153, 153)),
    (19, "traffic light", (250, 170, 30)),
    (20, "traffic sign", (220, 220, 0)),
    (21, "vegetation", (107, 142, 35)),
    (22, "terrain", (152, 251, 152)),
    (23, "sky", (70, 130, 180)),
    (24, "person", (220, 20, 60)),
    (25, "rider", (255, 0, 0)),
    (26, "car", (0, 0, 142)),
    (27, "truck", (0, 0, 70)),
    (28, "bus", (0, 60, 100)),
    (31, "train", (0, 80, 100)),
    (32, "motorcycle", (0, 0, 230)),
    (33, "bicycle", (119, 11, 32)),
)


class LabelScheme:
    """将输出类别的顺序、调色板和原始标签查表绑定在一起。"""

    def __init__(self, names, colors, id_mapping):
        """为所有未明确参与训练的原始像素预留忽略值 255。"""
        self.names = tuple(names)
        self.colors = np.array(colors, dtype=np.uint8)
        self.lookup = np.full(256, IGNORE_INDEX, dtype=np.uint8)
        for raw_id, train_id in id_mapping.items():
            self.lookup[raw_id] = train_id


def build_label_schemes():
    """用官方标签表构建 19 类，并按原有顺序构建项目五类。"""
    full_names = []
    full_colors = []
    full_mapping = {}

    five_names = ("building", "sky", "road", "vegetation", "other")
    five_colors = [(0, 0, 0)] * len(five_names)
    other_id = 4
    five_colors[other_id] = (230, 160, 45)
    five_mapping = {}

    for train_id, label in enumerate(CITYSCAPES_LABELS):
        raw_id, name, color = label
        full_names.append(name)
        full_colors.append(color)
        full_mapping[raw_id] = train_id

        # 五类的 ID 和颜色沿用既有权重的定义。
        if name in five_names:
            class_id = five_names.index(name)
            five_colors[class_id] = color
        else:
            class_id = other_id
        five_mapping[raw_id] = class_id

    five_classes = LabelScheme(five_names, five_colors, five_mapping)
    full_classes = LabelScheme(full_names, full_colors, full_mapping)
    return five_classes, full_classes


FIVE_CLASSES, CITYSCAPES_19 = build_label_schemes()
LABEL_SCHEMES = {5: FIVE_CLASSES, 19: CITYSCAPES_19}


def get_label_scheme(num_classes):
    """根据命令行或训练配置获取标签方案。"""
    if num_classes not in LABEL_SCHEMES:
        raise ValueError("Supported class counts are 5 and 19.")
    scheme = LABEL_SCHEMES[num_classes]
    return scheme


def label_scheme_from_checkpoint(checkpoint):
    """按保存的类别名称及顺序恢复方案，兼容已有五类权重。"""
    names = tuple(checkpoint["classes"])
    scheme = get_label_scheme(len(names))
    if names != scheme.names:
        raise ValueError("Checkpoint uses an unsupported class order.")
    return scheme


def remap_label_ids(raw_mask, label_scheme=FIVE_CLASSES):
    """将二维原始标签阵列转换为连续 trainId，保留 255 为忽略值。"""
    if raw_mask.ndim != 2 or raw_mask.dtype != np.uint8:
        raise ValueError("Expected an 8-bit single-channel Cityscapes labelIds mask.")
    class_ids = label_scheme.lookup[raw_mask]
    return class_ids
