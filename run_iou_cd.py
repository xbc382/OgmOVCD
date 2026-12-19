from __future__ import annotations

import argparse
import os
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from core import overlap_statistics
from models import Node
from pipeline import GraphCDPipeline, build_match_groups
from run_graph_cd import (
    add_candidate_args,
    add_data_args,
    add_sam3_args,
    build_dataset,
    candidate_config_from_args,
    save_run_config,
)
from utils_eval import Evaluator, Pixel_evaluation, binary_metrics

def greedy_pairs(iou: np.ndarray, threshold: float, strict: bool = True) -> List[Tuple[int, int]]:

    if iou.size == 0:
        return []
    n, m = iou.shape
    order = np.argsort(-iou.ravel(), kind="stable")
    used_a = np.zeros(n, dtype=bool)
    used_b = np.zeros(m, dtype=bool)
    pairs = []
    for idx in order:
        i, j = divmod(int(idx), m)
        if strict and iou[i, j] <= threshold:
            break
        if used_a[i] or used_b[j]:
            continue
        used_a[i] = used_b[j] = True
        pairs.append((i, j))
    return pairs

def iou_change_map(
    nodes_a: Sequence[Node],
    nodes_b: Sequence[Node],
    image_shape: Tuple[int, int],
    iou_threshold: float,
    unmatched_rule: str = "symdiff",
) -> np.ndarray:

    h, w = image_shape
    change = np.zeros((h, w), dtype=bool)
    if not nodes_a and not nodes_b:
        return change.astype(np.uint8)
    iou = overlap_statistics(nodes_a, nodes_b)["iou"]
    same = greedy_pairs(iou, iou_threshold, strict=True)
    rest_a = [i for i in range(len(nodes_a)) if i not in {p[0] for p in same}]
    rest_b = [j for j in range(len(nodes_b)) if j not in {p[1] for p in same}]

    if unmatched_rule == "symdiff" and rest_a and rest_b:
        sub_pairs = [(rest_a[si], rest_b[sj]) for si, sj in greedy_pairs(iou[np.ix_(rest_a, rest_b)], 0.0, strict=False)]
        for i, j in sub_pairs:
            change |= np.logical_xor(nodes_a[i].mask, nodes_b[j].mask)
        rest_a = [i for i in rest_a if i not in {p[0] for p in sub_pairs}]
        rest_b = [j for j in rest_b if j not in {p[1] for p in sub_pairs}]

    for i in rest_a:
        change |= nodes_a[i].mask
    for j in rest_b:
        change |= nodes_b[j].mask
    return change.astype(np.uint8)

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Baseline：SAM 3 候选掩码 + IoU 直接比较（无全局匹配）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)

    p.set_defaults(dedup=False, dbscan=False)
    g = p.add_argument_group("Baseline")
    g.add_argument("--iou-same-threshold", type=float, default=0.7, help="IoU 大于该值视为同一对象")
    g.add_argument("--unmatched-rule", choices=["symdiff", "object"], default="symdiff")
    g.add_argument("--output-dir", default="./result/iou_cd")
    g.add_argument("--eval", action="store_true")
    return p.parse_args()

def main() -> None:
    args = parse_args()
    dataset = build_dataset(args, return_binary=args.eval, return_semantic=False)
    candidate_cfg = candidate_config_from_args(args)

    pipeline = GraphCDPipeline(
        sam3_checkpoint=args.sam3_ckpt,
        prompts=args.prompts,
        candidate_cfg=candidate_cfg,
        device=args.device,
        resolution=args.resolution,
        window_size=args.window_size, window_stride=args.window_stride,
        merge_iou=args.merge_iou, merge_containment=args.merge_containment,
        merge_prompts=args.merge_prompts,
        confidence_threshold=args.confidence_threshold,
        feature_key=args.feature_key,
        cache_dir=args.cache_dir,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    evaluator = Evaluator(num_class=2) if args.eval else None
    print(f"[Baseline] {len(dataset)} 对影像 | 提示词 {args.prompts} | IoU 阈值 {args.iou_same_threshold} | {args.unmatched_rule}")

    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        sample = dataset[idx]
        img_a, img_b = sample[0], sample[1]
        shape = img_a.shape[:2]
        nodes_a_raw, nodes_b_raw = pipeline.get_raw_nodes(img_a, img_b, name=name)
        change = np.zeros(shape, dtype=np.uint8)
        groups, _ = build_match_groups(
            nodes_a_raw, nodes_b_raw, args.prompts, candidate_cfg, shape, flow="per_class"
        )
        for _, na, nb in groups:
            change = np.maximum(change, iou_change_map(na, nb, shape, args.iou_same_threshold, args.unmatched_rule))
        cv2.imwrite(os.path.join(args.output_dir, name), change * 255)
        if evaluator is not None:
            evaluator.add_batch(sample[2].astype(int), change.astype(int))
        if (idx + 1) % 20 == 0 or idx + 1 == len(dataset):
            print(f"  进度 {idx + 1}/{len(dataset)}")

    extra = {"num_pairs": len(dataset)}
    if evaluator is not None:
        Pixel_evaluation(evaluator, os.path.join(args.output_dir, f"{args.mode}_EvaResults.txt"), PixelEva=True)
        extra["metrics"] = binary_metrics(evaluator)
    print(f"[完成] 参数与结果已写入 {save_run_config(args, args.output_dir, extra)}")

if __name__ == "__main__":
    main()
