#!/usr/bin/env python3
"""将 SECOND 逐类二值标签 / 结果图中的白色像素改为各类别语义颜色（论文图6出图用），黑色保持不变。

注意：本脚本会【原地覆盖】图像文件。
  --binary-root 下的 SECOND_<类>/<split>/label 是评估用的真值标签，重着色后仍可评估（>0 即变化），
  但建议先备份或在副本上运行。颜色与 SECOND 调色板一致：树木为亮绿 (0,255,0)，低矮植被为暗绿 (0,128,0)。

用法：
  python recolor_binary_labels.py --binary-root ./SECOND_binary --result-root ./result --split test
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

# 文件夹后缀 -> 白色替换颜色
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "water": (0, 0, 255),
    "surface": (128, 128, 128),
    "low_vegetation": (0, 128, 0),
    "tree": (0, 255, 0),
    "building": (128, 0, 0),
    "play_ground": (255, 0, 0),
}

VALID_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ROOT = Path(__file__).resolve().parent


def class_name_from_folder(folder_name: str) -> str | None:
    if not folder_name.startswith("SECOND_"):
        return None
    suffix = folder_name[len("SECOND_") :]
    return suffix if suffix in CLASS_COLORS else None


def recolor_image(path: Path, color: Tuple[int, int, int]) -> bool:
    """
    将图像中白色/前景像素改为 color，黑色保持不变。
    返回是否发生了修改。
    """
    with Image.open(path) as img:
        arr = np.array(img)

    if arr.size == 0:
        return False

    # 灰度 / 单通道：>0 视为白色前景
    if arr.ndim == 2:
        white_mask = arr > 0
        if not white_mask.any():
            # 全黑：写成 RGB 黑色，保持格式统一
            out = np.zeros((*arr.shape, 3), dtype=np.uint8)
            Image.fromarray(out).save(path)
            return True
        out = np.zeros((*arr.shape, 3), dtype=np.uint8)
        out[white_mask] = np.array(color, dtype=np.uint8)
        Image.fromarray(out).save(path)
        return True

    if arr.ndim == 3:
        if arr.shape[2] == 4:
            rgb = arr[:, :, :3]
        else:
            rgb = arr[:, :, :3]
        # 接近白色的像素都视为前景（兼容 255 与略有偏差）
        white_mask = np.all(rgb >= 250, axis=-1)
        # 也把灰度图被存成 (H,W,1) 的情况兜住
        if rgb.shape[2] == 1:
            white_mask = rgb[:, :, 0] > 0
            out = np.zeros((rgb.shape[0], rgb.shape[1], 3), dtype=np.uint8)
            out[white_mask] = np.array(color, dtype=np.uint8)
            Image.fromarray(out).save(path)
            return True

        if not white_mask.any():
            # 已无白色：若已是目标色则跳过
            target = np.array(color, dtype=np.uint8)
            fg = ~np.all(rgb == 0, axis=-1)
            if fg.any() and np.all(rgb[fg] == target):
                return False
            # 全黑保持
            if not fg.any():
                return False
            # 其他前景色也统一改成目标色（保险）
            out = rgb.copy()
            out[fg] = target
            Image.fromarray(out).save(path)
            return True

        out = rgb.copy()
        out[white_mask] = np.array(color, dtype=np.uint8)
        # 非白非黑的像素若存在，也强制为黑色（保持二值语义）
        Image.fromarray(out).save(path)
        return True

    raise ValueError(f"不支持的图像维度: {arr.shape} @ {path}")


def process_dir(label_dir: Path, color: Tuple[int, int, int]) -> Tuple[int, int]:
    """处理目录下所有图像，返回 (修改数, 总数)。"""
    files = [p for p in label_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS]
    changed = 0
    for p in files:
        if recolor_image(p, color):
            changed += 1
    return changed, len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="SECOND 逐类二值图重着色（原地覆盖）")
    parser.add_argument("--binary-root", type=Path, default=ROOT / "SECOND_binary", help="逐类二值数据根目录")
    parser.add_argument("--result-root", type=Path, default=ROOT / "result", help="结果根目录（SECOND_<类> 子目录）")
    parser.add_argument("--split", default="test", help="数据划分子目录名")
    args = parser.parse_args()
    binary_root = args.binary_root
    result_root = args.result_root

    tasks = []

    # SECOND_binary: SECOND_*/test/label
    if binary_root.exists():
        for class_dir in sorted(binary_root.iterdir()):
            if not class_dir.is_dir():
                continue
            name = class_name_from_folder(class_dir.name)
            if name is None:
                continue
            label_dir = class_dir / args.split / "label"
            if label_dir.is_dir():
                tasks.append((class_dir.name, label_dir, CLASS_COLORS[name]))

    # result: SECOND_* 目录内直接就是标签
    if result_root.exists():
        for class_dir in sorted(result_root.iterdir()):
            if not class_dir.is_dir():
                continue
            name = class_name_from_folder(class_dir.name)
            if name is None:
                continue
            tasks.append((f"result/{class_dir.name}", class_dir, CLASS_COLORS[name]))

    if not tasks:
        raise SystemExit("未找到需要处理的标签目录。")

    total_changed = 0
    total_files = 0
    for tag, path, color in tasks:
        changed, n = process_dir(path, color)
        total_changed += changed
        total_files += n
        print(f"[完成] {tag}: 修改 {changed}/{n}, 白色 -> {list(color)}, 目录 {path}")

    print(f"\n全部完成: 共处理 {total_files} 张, 其中修改 {total_changed} 张。")


if __name__ == "__main__":
    main()
