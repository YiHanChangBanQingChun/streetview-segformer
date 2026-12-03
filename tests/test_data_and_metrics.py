"""覆盖训练和验证共用的标签映射、配对与统计规则。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from streetview_segformer.data import inspect_split, require_split
from streetview_segformer.labels import CITYSCAPES_19, FIVE_CLASSES, label_scheme_from_checkpoint, remap_label_ids
from streetview_segformer.metrics import segmentation_metrics, update_confusion


class CityscapesTests(unittest.TestCase):
    """验证原始 Cityscapes 数据进入训练前的约定。"""

    def test_label_mapping_keeps_void(self):
        """目标类别、other 与忽略像素应得到不同 ID。"""
        raw = np.array([[11, 23, 7, 21, 26, 8, 0, 255]], dtype=np.uint8)
        mapped = remap_label_ids(raw)
        self.assertEqual(mapped.tolist(), [[0, 1, 2, 3, 4, 4, 255, 255]])

    def test_cityscapes_standard_train_ids_and_colors(self):
        """验证所有官方有效 ID、忽略值以及四个易混淆的类别颜色。"""
        raw_ids = [7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]
        raw = np.array([raw_ids + [0, 9, 18, 29, 30, 255]], dtype=np.uint8)
        mapped = remap_label_ids(raw, CITYSCAPES_19)
        expected = list(range(19)) + [255] * 6
        self.assertEqual(mapped.tolist(), [expected])
        self.assertEqual(CITYSCAPES_19.names[1], "sidewalk")
        self.assertEqual(CITYSCAPES_19.colors[1].tolist(), [244, 35, 232])
        self.assertEqual(CITYSCAPES_19.colors[6].tolist(), [250, 170, 30])
        self.assertEqual(CITYSCAPES_19.colors[13].tolist(), [0, 0, 142])
        self.assertEqual(CITYSCAPES_19.colors[18].tolist(), [119, 11, 32])

    def test_checkpoint_requires_exact_label_order(self):
        """从旧五类和新 19 类权重恢复方案，拒绝顺序错误的类名。"""
        self.assertIs(label_scheme_from_checkpoint({"classes": FIVE_CLASSES.names}), FIVE_CLASSES)
        self.assertIs(label_scheme_from_checkpoint({"classes": CITYSCAPES_19.names}), CITYSCAPES_19)
        reversed_names = tuple(reversed(CITYSCAPES_19.names))
        with self.assertRaisesRegex(ValueError, "unsupported class order"):
            label_scheme_from_checkpoint({"classes": reversed_names})

    def test_cityscapes_19_metrics(self):
        """验证最高 trainId 能计入混淆矩阵，并保留 19 个指标键。"""
        confusion = np.zeros((19, 19), dtype=np.int64)
        target = np.array([[0, 18, 18, 255]])
        predicted = np.array([[0, 18, 0, 1]])
        update_confusion(confusion, target, predicted)
        metrics = segmentation_metrics(confusion, CITYSCAPES_19.names)
        self.assertEqual(len(metrics["iou"]), 19)
        self.assertEqual(metrics["iou"]["road"], 0.5)
        self.assertEqual(metrics["iou"]["bicycle"], 0.5)
        self.assertIsNone(metrics["iou"]["sidewalk"])
        self.assertEqual(int(confusion.sum()), 3)

    def test_split_pairs_by_city_and_stem(self):
        """只匹配同一城市内同名文件，缺失掩膜可明确报出。"""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "leftImg8bit" / "val" / "frankfurt"
            masks = root / "gtFine" / "val" / "frankfurt"
            images.mkdir(parents=True)
            masks.mkdir(parents=True)
            (images / "frankfurt_000001_000001_leftImg8bit.png").touch()
            (images / "frankfurt_000001_000002_leftImg8bit.png").touch()
            (masks / "frankfurt_000001_000001_gtFine_labelIds.png").touch()

            pairs, report = inspect_split(root, "val")
            self.assertEqual(len(pairs), 1)
            self.assertEqual(report["missing_masks"], 1)
            self.assertEqual(report["sample_missing_masks"],
                             [("frankfurt", "frankfurt_000001_000002")])
            with self.assertRaisesRegex(ValueError, "Incomplete Cityscapes val"):
                require_split(root, "val")

    def test_metrics_ignore_void_and_count_false_positives(self):
        """忽略像素不进矩阵，仅有误报的类别仍参与 mIoU。"""
        confusion = np.zeros((5, 5), dtype=np.int64)
        target = np.array([[0, 0, 1, 255]])
        predicted = np.array([[0, 1, 4, 2]])
        update_confusion(confusion, target, predicted)

        metrics = segmentation_metrics(confusion)
        self.assertEqual(int(confusion.sum()), 3)
        self.assertEqual(metrics["iou"]["building"], 0.5)
        self.assertEqual(metrics["iou"]["other"], 0.0)
        self.assertIsNone(metrics["iou"]["road"])
        self.assertAlmostEqual(metrics["miou"], 1 / 6)
