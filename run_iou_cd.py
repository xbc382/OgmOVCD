"""
run_iou_cd.py —— 消融实验 Baseline（论文表1第一行）：SAM 3 候选掩码 + 仅凭 IoU 直接比较，无全局匹配。

规则（每个提示词独立处理，最后按像素取并集）：
  1. 对两时相同一提示词的候选掩码两两计算 IoU；
  2. IoU > --iou-same-threshold 的节点对按 IoU 从高到低一对一贪心配对，视为同一对象（不标变化）；
  3. 其余掩码按 --unmatched-rule 生成变化：
       symdiff：剩余掩码再按 IoU 贪心配对，取对称差 (A∪B)-(A∩B) 为变化，落单的掩码整块为变化
                （论文原 Baseline 的做法）；
       object ：所有未配对的掩码整块为变化，出图规则与主方法相同。
                审稿意见 8 要求在相同候选掩码上比较匹配策略，建议用 object，
                否则 Baseline 与主方法之间的差距同时包含了“匹配策略”和“出图规则”两种因素。

参数修改方式
  - 数据 / SAM 3 参数、候选掩码优化参数与 run_graph_cd.py 完全相同（同名同义，说明见该文件头部），
    命令行覆盖即可；与主方法使用同一个 --cache-dir 时，两者的候选掩码完全一致。
  - Baseline 默认【不做】候选掩码优化（论文 Baseline 不含该模块）；
    需要与主方法使用同一批优化后候选时，加 --dedup --dbscan。
  - Baseline 专有参数：
      --iou-same-threshold  IoU 大于该值视为同一对象（0.7）
      --unmatched-rule      symdiff / object（symdiff）
  - 完整生效参数与评估指标写入 <output-dir>/run_config.json。

示例
  python run_iou_cd.py --data-root /root/autodl-tmp/LEVIR-CD --mode test --prompts building \\
      --sam3-ckpt /root/autodl-tmp/sam3_graph/sam3/model/sam3.pt \\
      --cache-dir ./cache/LEVIR-CD_test --unmatched-rule object --output-dir ./result/LEVIR-CD_iou --eval
"""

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
    """按 IoU 从高到低一对一贪心配对；strict=True 时只保留 IoU > threshold 的节点对。"""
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
    """单个提示词的 Baseline 变化图（uint8 0/1）。"""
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
    # Baseline 默认不做候选掩码优化（论文表1 Baseline 定义）；需要时加 --dedup / --dbscan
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
    # 只用 GraphCDPipeline 的 SAM 3 推理、缓存与候选优化部分，不用其匹配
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
