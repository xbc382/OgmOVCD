"""
second_binary.py —— 数据读取（LEVIR-CD / WHU-CD / SECOND / CLCD 等双时相变化检测数据集，numpy 实现）

目录约定
  <root>/<mode>/A/        前一时相影像
  <root>/<mode>/B/        后一时相影像（与 A 同名）
  <root>/<mode>/label/    二值变化标签（与 A 同主文件名；>0 视为变化）            —— 二值任务
  <root>/<mode>/label1/   前一时相语义标签（SECOND 彩色或索引图）               —— 语义任务
  <root>/<mode>/label2/   后一时相语义标签

SECOND 逐类二值数据（论文表3）由 second_semantic_to_binary.py 生成，目录结构同二值任务。

本文件还定义了 SECOND 的类别名（同时作为默认开放词汇提示词）与调色板。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
from skimage import io

# SECOND 类别顺序（索引即语义标签值）；除 unchanged 外的名称同时是默认提示词
CLASSES = [
    "unchanged",
    "water",
    "ground",          # 非植被地表 (non-vegetated ground surface)
    "low vegetation",
    "tree",
    "building",
    "sports field",    # 游乐场 / 运动场 (playground)
]
COLORMAP = [
    [255, 255, 255],
    [0, 0, 255],
    [128, 128, 128],
    [0, 128, 0],
    [0, 255, 0],
    [128, 0, 0],
    [255, 0, 0],
]
DEFAULT_PROMPTS = [c for c in CLASSES if c != "unchanged"]
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def color_to_index(color_label: np.ndarray) -> np.ndarray:
    """RGB 语义标签 → 类别索引图。"""
    color_label = color_label[:, :, :3]
    index_label = np.zeros(color_label.shape[:2], dtype=np.uint8)
    mapped = np.zeros(color_label.shape[:2], dtype=bool)
    for i, color in enumerate(COLORMAP):
        mask = (color_label == color).all(axis=2)
        index_label[mask] = i
        mapped |= mask
    n_unmapped = int((~mapped).sum())
    if n_unmapped > 0:
        raise ValueError(f"发现 {n_unmapped} 个未映射的像素颜色，请检查标签数据")
    return index_label


def make_binary_change(label_a: np.ndarray, label_b: np.ndarray) -> np.ndarray:
    """由两期语义标签生成二值变化图。"""
    return (label_a != label_b).astype(np.uint8)


def _list_images(folder: str) -> List[str]:
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def _stem_index(folder: str) -> Dict[str, str]:
    return {os.path.splitext(f)[0]: f for f in _list_images(folder)}


def read_name_list(list_file: str) -> List[str]:
    """读取样本列表文件：每行一个文件名（带不带扩展名均可），# 开头为注释。"""
    names = []
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
    return names


class ChangeDetectionPairDataset:
    """双时相影像对数据集。标签按主文件名与影像配对（而非按排序后的下标），避免错位。"""

    def __init__(
        self,
        root: str,
        mode: str = "test",
        rgb_label: bool = False,
        return_binary: bool = False,
        return_semantic: bool = False,
        list_file: Optional[str] = None,
        limit: int = 0,
    ):
        self.root = root
        self.mode = mode
        self.rgb_label = rgb_label
        self.return_binary = return_binary
        self.return_semantic = return_semantic

        split_dir = os.path.join(root, mode)
        self.img_a_dir = os.path.join(split_dir, "A")
        self.img_b_dir = os.path.join(split_dir, "B")
        self.label_dir = os.path.join(split_dir, "label")
        self.label1_dir = os.path.join(split_dir, "label1")
        self.label2_dir = os.path.join(split_dir, "label2")
        for d in (self.img_a_dir, self.img_b_dir):
            if not os.path.isdir(d):
                raise FileNotFoundError(f"缺少影像目录: {d}")

        image_list = _list_images(self.img_a_dir)
        if list_file:
            wanted = read_name_list(list_file)
            by_stem = {os.path.splitext(f)[0]: f for f in image_list}
            missing = [w for w in wanted if os.path.splitext(w)[0] not in by_stem]
            if missing:
                raise FileNotFoundError(f"列表文件中有 {len(missing)} 个样本在 {self.img_a_dir} 中不存在，例如 {missing[:3]}")
            image_list = [by_stem[os.path.splitext(w)[0]] for w in wanted]
        if limit and limit > 0:
            image_list = image_list[:limit]
        self.image_list = image_list

        b_index = _stem_index(self.img_b_dir)
        self._b_names = [self._lookup(b_index, f, self.img_b_dir) for f in self.image_list]

        self._label_names: List[str] = []
        self._label1_names: List[str] = []
        self._label2_names: List[str] = []
        if return_semantic:
            for d in (self.label1_dir, self.label2_dir):
                if not os.path.isdir(d):
                    raise FileNotFoundError(f"语义模式需要目录 {d}")
            i1, i2 = _stem_index(self.label1_dir), _stem_index(self.label2_dir)
            self._label1_names = [self._lookup(i1, f, self.label1_dir) for f in self.image_list]
            self._label2_names = [self._lookup(i2, f, self.label2_dir) for f in self.image_list]
        elif return_binary:
            if not os.path.isdir(self.label_dir):
                raise FileNotFoundError(f"二值评估需要标签目录 {self.label_dir}")
            il = _stem_index(self.label_dir)
            self._label_names = [self._lookup(il, f, self.label_dir) for f in self.image_list]

    @staticmethod
    def _lookup(index: Dict[str, str], image_name: str, folder: str) -> str:
        stem = os.path.splitext(image_name)[0]
        if stem not in index:
            raise FileNotFoundError(f"在 {folder} 中找不到与 {image_name} 对应的文件")
        return index[stem]

    def __len__(self) -> int:
        return len(self.image_list)

    def get_mask_name(self, idx: int) -> str:
        """输出文件名（统一保存为 .png，避免 .jpg 有损压缩破坏二值图）。"""
        return os.path.splitext(self.image_list[idx])[0] + ".png"

    def __getitem__(self, idx: int):
        img_a = io.imread(os.path.join(self.img_a_dir, self.image_list[idx]))
        img_b = io.imread(os.path.join(self.img_b_dir, self._b_names[idx]))

        if self.return_semantic:
            sem_a = io.imread(os.path.join(self.label1_dir, self._label1_names[idx]))
            sem_b = io.imread(os.path.join(self.label2_dir, self._label2_names[idx]))
            sem_a = color_to_index(sem_a) if sem_a.ndim == 3 else sem_a.astype(np.uint8)
            sem_b = color_to_index(sem_b) if sem_b.ndim == 3 else sem_b.astype(np.uint8)
            return img_a, img_b, sem_a, sem_b

        if self.return_binary:
            label = io.imread(os.path.join(self.label_dir, self._label_names[idx]))
            if self.rgb_label and label.ndim == 3:
                label = color_to_index(label)
            elif label.ndim == 3:
                label = label[:, :, :3].max(axis=2)
            return img_a, img_b, (label > 0).astype(np.uint8)

        return img_a, img_b


# 兼容旧名称
SecondImagePairDataset = ChangeDetectionPairDataset
