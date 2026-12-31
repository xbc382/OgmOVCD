from __future__ import annotations
import argparse
import shutil
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from PIL import Image
SEMANTIC_COLORS: Dict[str, Tuple[int, int, int]] = {'water': (0, 0, 255), 'surface': (128, 128, 128), 'low_vegetation': (0, 128, 0), 'tree': (0, 255, 0), 'building': (128, 0, 0), 'play_ground': (255, 0, 0)}
VALID_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='将 SECOND 语义变化数据集拆分为按类别的二值变化数据集。')
    parser.add_argument('--second-root', type=Path, required=True, help='SECOND 数据集根目录（其下应有 <split>/A、<split>/B、<split>/label1、<split>/label2）。')
    parser.add_argument('--split', default='test', help='要转换的数据划分子目录名（默认 test）。')
    parser.add_argument('--output-root', type=Path, required=True, help='输出根目录，脚本会在其中创建 SECOND_water/test 等子目录。')
    parser.add_argument('--overwrite', action='store_true', help='若输出目录已存在则覆盖（先删除再重建）。')
    parser.add_argument('--skip-copy-ab', action='store_true', help='不复制 A/B 文件夹，仅生成 label 二值标签。')
    return parser.parse_args()

def collect_image_files(root: Path) -> Dict[Path, Path]:
    files: Dict[Path, Path] = {}
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            rel = p.relative_to(root)
            files[rel] = p
    return files

def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert('RGB'), dtype=np.uint8)

def make_binary_label(img1: np.ndarray, img2: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
    if img1.shape != img2.shape:
        raise ValueError(f'图像尺寸不一致: {img1.shape} vs {img2.shape}')
    color_arr = np.array(color, dtype=np.uint8)
    mask1 = np.all(img1 == color_arr, axis=-1)
    mask2 = np.all(img2 == color_arr, axis=-1)
    white_mask = np.logical_xor(mask1, mask2)
    out = np.zeros_like(img1, dtype=np.uint8)
    out[white_mask] = np.array([255, 255, 255], dtype=np.uint8)
    return out

def prepare_output_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists():
        if overwrite:
            shutil.rmtree(out_dir)
        else:
            raise FileExistsError(f'输出目录已存在: {out_dir} （可加 --overwrite）')
    out_dir.mkdir(parents=True, exist_ok=True)

def copy_ab(data_root: Path, class_split_dir: Path, skip_copy_ab: bool) -> None:
    if skip_copy_ab:
        return
    for name in ('A', 'B'):
        src = data_root / name
        dst = class_split_dir / name
        if not src.exists():
            raise FileNotFoundError(f'缺少输入目录: {src}')
        shutil.copytree(src, dst)

def process_one_class(class_name: str, color: Tuple[int, int, int], data_root: Path, output_root: Path, overwrite: bool, skip_copy_ab: bool, split: str='test') -> None:
    label1_dir = data_root / 'label1'
    label2_dir = data_root / 'label2'
    if not label1_dir.exists() or not label2_dir.exists():
        raise FileNotFoundError(f'输入目录缺少 label1 或 label2: {data_root}')
    class_dir = output_root / f'SECOND_{class_name}'
    class_split_dir = class_dir / split
    prepare_output_dir(class_split_dir, overwrite=overwrite)
    copy_ab(data_root, class_split_dir, skip_copy_ab=skip_copy_ab)
    out_label_dir = class_split_dir / 'label'
    out_label_dir.mkdir(parents=True, exist_ok=True)
    files1 = collect_image_files(label1_dir)
    files2 = collect_image_files(label2_dir)
    common = sorted(set(files1.keys()) & set(files2.keys()))
    if not common:
        raise RuntimeError('label1 与 label2 没有找到同名图像文件。')
    missing_in_2 = sorted(set(files1.keys()) - set(files2.keys()))
    missing_in_1 = sorted(set(files2.keys()) - set(files1.keys()))
    if missing_in_2:
        print(f'[警告] label2 缺少 {len(missing_in_2)} 个文件（将忽略这些文件）')
    if missing_in_1:
        print(f'[警告] label1 缺少 {len(missing_in_1)} 个文件（将忽略这些文件）')
    for rel in common:
        img1 = load_rgb(files1[rel])
        img2 = load_rgb(files2[rel])
        binary = make_binary_label(img1, img2, color)
        out_rel = rel.with_suffix('.png')
        out_path = out_label_dir / out_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(binary).save(out_path)
    print(f'[完成] SECOND_{class_name}: 共处理 {len(common)} 对标签, 输出到 {out_label_dir}')

def validate_input_root(second_root: Path, split: str='test') -> Path:
    data_root = second_root / split
    if not data_root.exists():
        raise FileNotFoundError(f'SECOND 根目录缺少 {split}/ 子目录: {data_root}')
    required = ['A', 'B', 'label1', 'label2']
    for name in required:
        p = data_root / name
        if not p.exists():
            raise FileNotFoundError(f'SECOND/{split} 缺少子目录: {p}')
    return data_root

def main() -> None:
    args = parse_args()
    second_root = args.second_root.resolve()
    output_root = args.output_root.resolve()
    data_root = validate_input_root(second_root, args.split)
    output_root.mkdir(parents=True, exist_ok=True)
    for class_name, color in SEMANTIC_COLORS.items():
        process_one_class(class_name=class_name, color=color, data_root=data_root, output_root=output_root, overwrite=args.overwrite, skip_copy_ab=args.skip_copy_ab, split=args.split)
    print('\n全部类别处理完成。')
if __name__ == '__main__':
    main()
