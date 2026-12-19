# -*- coding: utf-8 -*-
"""
run_mask_perturbation.py —— 候选掩码受控扰动测试（审稿意见 10：漏分割、过分割）

═══════════════════════════════════════════════════════════════════════════════
做法
═══════════════════════════════════════════════════════════════════════════════
在缓存的 SAM 3 候选掩码（候选掩码优化之前的原始候选）上施加三类人为扰动，标签不变，
比较各方法的指标随扰动强度的变化。不重跑 SAM 3，只需要已有的节点缓存（--cache-dir）。

  drop   删除：每个候选以概率 p 被整体删除，模拟目标漏检（对象级漏分割）。
  split  拆分：每个候选以概率 p 被一条垂直于其主轴的直线切成两块，模拟过分割；
         切分位置取该候选像素在主轴上投影的 30%–70% 分位之间的随机值，两块均不少于 4 像素，否则不拆。
  erode  腐蚀：所有候选做半径 r 像素的形态学腐蚀（椭圆结构元），模拟边界收缩与局部漏分割；
         腐蚀后为空的候选被删除（小目标随之漏检）。影像边界处不腐蚀（目标在画面外仍延续）。

扰动对象 --perturb-side：
  t2（默认）只扰动后一时相，前一时相作为参照，与配准偏移测试（run_shift_robustness.py）一致；
  both       两个时相各自独立扰动（同一强度），更接近两期分割都有误差的情形。

特征与置信度：拆分、腐蚀后的候选沿用原候选的特征向量与置信度（缓存只保存了池化后的特征，
  无法按新掩码重新池化），质心与面积按新掩码重新计算。因此本测试考察的是候选掩码优化、匹配与
  结构校验对掩码几何误差的敏感性，不包含特征随掩码变化的影响。

随机性：每对影像、每个时相为每个候选抽取一个固定的随机数 u，u < p 时被删除 / 拆分。
  同一重复内各强度共用这组随机数，因此强度增大时扰动集合单调扩大（p=0.2 删除的候选包含 p=0.1
  删除的全部候选），曲线不受不同强度之间抽样差异的干扰。--repeats 次重复使用不同随机数，
  混淆矩阵跨重复累计。腐蚀没有随机性，只运行一次。结果只由 --seed 决定，可复现。

对比方法 --variants（与 run_shift_robustness.py 相同，默认 full baseline）：
  full 完整方法；baseline IoU 直接比较；另可选 static / diag / iou / nograph / nocand。

═══════════════════════════════════════════════════════════════════════════════
输出（<output-dir>/）
═══════════════════════════════════════════════════════════════════════════════
  perturb_results.csv   每个 (方法, 扰动类型, 强度) 的 IoU / F1 / Precision / Recall、相对无扰动的下降，
                        以及被扰动时相每对影像的平均候选数（检查扰动是否生效）
  perturb_iou.png       三栏（删除 / 拆分 / 腐蚀），x = 扰动强度，y = IoU，每个方法一条线
  perturb_f1.png
  run_config.json

示例（LEVIR-CD 测试集，与正式实验共用缓存，几分钟即可完成）
  python run_mask_perturbation.py --data-root /root/autodl-tmp/LEVIR-CD --mode test --prompts building \\
      --sam3-ckpt /root/autodl-tmp/sam3_graph/sam3/model/sam3.pt --cache-dir ./cache/LEVIR-CD_test \\
      --output-dir ./result/perturb_LEVIR
  # 两个时相都扰动、5 次重复、只看拆分
  ... --perturb-side both --repeats 5 --perturbations split
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import plot_utils as pu
from models import Node
from run_graph_cd import (
    add_candidate_args,
    add_data_args,
    add_flow_args,
    add_graph_args,
    add_matching_args,
    add_sam3_args,
    build_dataset,
    build_pipeline,
    save_run_config,
)
from run_shift_robustness import VARIANT_LABELS, VARIANTS, build_variants, run_variants
from utils_eval import Evaluator, binary_metrics

PERTURBATIONS = ("drop", "split", "merge", "erode")
PERTURB_LABELS = {"drop": "Deleted candidates (%)", "split": "Split candidates (%)",
                  "merge": "Merged candidates (%)", "erode": "Erosion radius (px)"}
PERTURB_TITLES = {"drop": "Deletion (missed objects)", "split": "Splitting (over-segmentation)",
                  "merge": "Merging (under-segmentation)", "erode": "Erosion (boundary shrinkage)"}
MERGE_MAX_GAP = 2           # 合并候选时，外接框间隙不超过该值（像素）视为“相邻或重叠”
MIN_PIECE_PX = 4            # 拆分后每块的最少像素数
SPLIT_QUANTILES = (0.3, 0.7)  # 切分位置：主轴投影分位数的取值范围


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="候选掩码受控扰动测试（审稿意见 10）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p, with_visualize=False)
    g = p.add_argument_group("掩码扰动")
    g.add_argument("--perturbations", nargs="+", choices=PERTURBATIONS, default=list(PERTURBATIONS))
    g.add_argument("--drop-rates", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4],
                   help="删除比例（每个候选被删除的概率）")
    g.add_argument("--split-rates", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4],
                   help="拆分比例（每个候选被拆成两块的概率）")
    g.add_argument("--merge-rates", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4],
                   help="合并比例（每个候选与相邻同类候选合并的概率）")
    g.add_argument("--erode-radii", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="腐蚀半径（像素）")
    g.add_argument("--perturb-side", choices=["t2", "both"], default="t2",
                   help="t2：只扰动后一时相；both：两个时相独立扰动")
    g.add_argument("--repeats", type=int, default=3, help="删除 / 拆分的重复次数（不同随机数，混淆矩阵累计）")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--variants", nargs="+", choices=VARIANTS,
                   default=["full", "baseline", "nograph", "iou"])
    g.add_argument("--baseline-rule", choices=["symdiff", "object"], default="object",
                   help="Baseline 未配对掩码的出图规则（object 与主方法一致）")
    g.add_argument("--iou-same-threshold", type=float, default=0.7, help="Baseline：IoU 大于该值视为同一对象")
    p.set_defaults(output_dir="./result/mask_perturbation", eval=True)
    args = p.parse_args(argv)
    for name in ("drop_rates", "split_rates", "merge_rates"):
        if any(not 0.0 <= r <= 1.0 for r in getattr(args, name)):
            raise ValueError(f"--{name.replace('_', '-')} 的取值必须在 [0,1] 内")
    if any(r < 0 for r in args.erode_radii):
        raise ValueError("--erode-radii 必须为非负整数")
    if args.repeats < 1:
        raise ValueError("--repeats 至少为 1")
    return args


# ─────────────────────────────────────────────────────────────────────────────
# 扰动
# ─────────────────────────────────────────────────────────────────────────────


def new_node(node: Node, mask: np.ndarray, node_id: Optional[int] = None) -> Optional[Node]:
    """按新掩码新建节点（重算质心与面积，沿用特征与置信度；不继承几何缓存与 outlier 标记）。"""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return Node(node.node_id if node_id is None else node_id, node.time, node.label, mask, node.score,
                (float(xs.mean()), float(ys.mean())), int(xs.size), node.feat)


def draw_randoms(seed: int, repeat: int, pair_idx: int, side: int, n: int) -> Dict[str, np.ndarray]:
    """一对影像、一个时相、一次重复的随机数（各强度共用，使扰动集合随强度单调扩大）。"""
    rng = np.random.default_rng([seed, repeat, pair_idx, side])
    return {"drop": rng.random(n), "split": rng.random(n), "merge": rng.random(n),
            "q": rng.uniform(*SPLIT_QUANTILES, n)}


def split_mask(mask: np.ndarray, q: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """用垂直于主轴、位于主轴投影 q 分位处的直线把掩码切成两块；任一块过小时返回 None。"""
    ys, xs = np.nonzero(mask)
    if xs.size < 2 * MIN_PIECE_PX:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0)
    w, v = np.linalg.eigh(pts.T @ pts)
    t = pts @ v[:, int(np.argmax(w))]
    first = t <= np.quantile(t, q)
    if first.sum() < MIN_PIECE_PX or (~first).sum() < MIN_PIECE_PX:
        return None
    m1 = np.zeros(mask.shape, dtype=bool)
    m2 = np.zeros(mask.shape, dtype=bool)
    m1[ys[first], xs[first]] = True
    m2[ys[~first], xs[~first]] = True
    return m1, m2


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    # 默认边界值对腐蚀相当于 +∞：影像边界处不腐蚀
    return cv2.erode(mask.astype(np.uint8), kernel) > 0


def perturb_nodes(nodes: Sequence[Node], kind: str, level: float, rnd: Dict[str, np.ndarray]) -> List[Node]:
    """对一个时相的候选施加一种扰动；level 为删除 / 拆分比例或腐蚀半径。level=0 时原样返回。"""
    if level <= 0:
        return list(nodes)
    if kind == "drop":
        return [n for n, u in zip(nodes, rnd["drop"]) if u >= level]
    if kind == "split":
        out: List[Node] = []
        next_id = max((n.node_id for n in nodes), default=0) + 1
        for n, u, q in zip(nodes, rnd["split"], rnd["q"]):
            parts = split_mask(n.mask, float(q)) if u < level else None
            if parts is None:
                out.append(n)
                continue
            out.append(new_node(n, parts[0]))
            out.append(new_node(n, parts[1], next_id))
            next_id += 1
        return out
    if kind == "merge":
        def bbox(m):
            ys, xs = np.nonzero(m)
            return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        used = set()
        out: List[Node] = []
        for i, n in enumerate(nodes):
            if i in used:
                continue
            if rnd["merge"][i] >= level:
                out.append(n)
                continue
            bx0, by0, bx1, by1 = bbox(n.mask)
            best, best_gap = None, None
            for j in range(i + 1, len(nodes)):
                if j in used or nodes[j].label != n.label:
                    continue
                mx0, my0, mx1, my1 = bbox(nodes[j].mask)
                gx = max(0, max(bx0, mx0) - min(bx1, mx1))
                gy = max(0, max(by0, my0) - min(by1, my1))
                gap = gx + gy
                if gap <= MERGE_MAX_GAP and (best is None or gap < best_gap):
                    best, best_gap = j, gap
            if best is None:
                out.append(n)
                continue
            m = nodes[best]
            keep = n if n.score >= m.score else m
            nn = new_node(keep, (n.mask | m.mask).astype(bool))
            if nn is not None:
                out.append(nn)
            used.add(best)
        return out
    if kind == "erode":
        out = []
        for n in nodes:
            nn = new_node(n, erode_mask(n.mask, int(level)))
            if nn is not None:
                out.append(nn)
        return out
    raise ValueError(f"未知的扰动类型 {kind}")


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.task_mode != "binary":
        raise ValueError("扰动测试只支持二值任务（--task-mode binary）")
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.cache_dir:
        args.cache_dir = os.path.join(args.output_dir, "node_cache")

    levels = {
        "drop": sorted({0.0, *map(float, args.drop_rates)}),
        "split": sorted({0.0, *map(float, args.split_rates)}),
        "merge": sorted({0.0, *map(float, args.merge_rates)}),
        "erode": sorted({0, *map(int, args.erode_radii)}),
    }
    kinds = list(dict.fromkeys(args.perturbations))
    both = args.perturb_side == "both"

    dataset = build_dataset(args, return_binary=True, return_semantic=False)
    pipeline = build_pipeline(args)
    variants = build_variants(args.variants, pipeline)
    evaluators = {(v, k, lv): Evaluator(num_class=2) for v in variants for k in kinds for lv in levels[k]}
    counts = {(k, lv): [0, 0] for k in kinds for lv in levels[k]}  # [候选总数, 计数次数]
    print(f"[开始] {args.mode} 集 {len(dataset)} 对 | 扰动 {kinds} | 时相 {args.perturb_side} | "
          f"重复 {args.repeats} 次 | 方法 {list(variants)}")

    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        img_a, img_b, gt = dataset[idx]
        shape = img_a.shape[:2]
        gt_i = gt.astype(int)
        nodes_a, nodes_b = pipeline.get_raw_nodes(img_a, img_b, name=name)
        pipeline._neighbors.clear()  # 邻接缓存只在同一对影像内复用

        clean = run_variants(pipeline, variants, nodes_a, nodes_b, shape, args)
        n_clean = len(nodes_b) + (len(nodes_a) if both else 0)
        for k in kinds:
            for v, change in clean.items():
                evaluators[(v, k, levels[k][0])].add_batch(gt_i, change.astype(int))
            counts[(k, levels[k][0])][0] += n_clean
            counts[(k, levels[k][0])][1] += 1

        for k in kinds:
            positive = [lv for lv in levels[k] if lv > 0]
            for rep in range(1 if k == "erode" else args.repeats):
                rnd_b = draw_randoms(args.seed, rep, idx, 2, len(nodes_b))
                rnd_a = draw_randoms(args.seed, rep, idx, 1, len(nodes_a)) if both else None
                for lv in positive:
                    na = perturb_nodes(nodes_a, k, lv, rnd_a) if both else nodes_a
                    nb = perturb_nodes(nodes_b, k, lv, rnd_b)
                    maps = run_variants(pipeline, variants, na, nb, shape, args)
                    for v, change in maps.items():
                        evaluators[(v, k, lv)].add_batch(gt_i, change.astype(int))
                    counts[(k, lv)][0] += len(nb) + (len(na) if both else 0)
                    counts[(k, lv)][1] += 1
        if (idx + 1) % 10 == 0 or idx + 1 == len(dataset):
            print(f"  进度 {idx + 1}/{len(dataset)}")

    # ── 汇总 ──
    metrics = {key: binary_metrics(ev) for key, ev in evaluators.items()}
    rows = []
    for v in variants:
        for k in kinds:
            ref = metrics[(v, k, levels[k][0])]
            for lv in levels[k]:
                m = metrics[(v, k, lv)]
                total, times = counts[(k, lv)]
                row = {"variant": v, "perturbation": k, "level": lv, "perturb_side": args.perturb_side,
                       "repeats": 1 if (k == "erode" or lv == 0) else args.repeats,
                       **{key: m.get(key) for key in ("IoU", "F1", "Precision", "Recall")},
                       "cands_per_pair": total / times if times else None}
                for key in ("IoU", "F1"):
                    r0, cur = ref.get(key), m.get(key)
                    row[f"{key}_drop"] = (r0 - cur) if (r0 is not None and cur is not None) else None
                rows.append(row)
    with open(os.path.join(args.output_dir, "perturb_results.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    side_txt = "T2 perturbed" if not both else "T1 and T2 perturbed independently"
    for metric in ("IoU", "F1"):
        fig, axes = pu.plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds), 4.3), squeeze=False)
        for ax, k in zip(axes[0], kinds):
            xs = [lv * 100 if k != "erode" else lv for lv in levels[k]]
            series = []
            for v in variants:
                y = [metrics[(v, k, lv)].get(metric) for lv in levels[k]]
                series.append({"label": VARIANT_LABELS[v], "x": xs,
                               "y": [np.nan if val is None else val * 100 for val in y]})
            pu.line_chart(ax, series, PERTURB_LABELS[k], f"{metric} (%)", title=PERTURB_TITLES[k])
            ax.set_xticks(xs)
        fig.suptitle(f"Robustness to candidate-mask perturbation ({side_txt})", fontsize=11)
        pu.save(fig, os.path.join(args.output_dir, f"perturb_{metric.lower()}.png"))

    save_run_config(args, args.output_dir, {"num_pairs": len(dataset), "levels": levels, "results": rows})
    for v in variants:
        for k in kinds:
            line = " ".join(f"{lv}:{(metrics[(v, k, lv)].get('IoU') or 0) * 100:.2f}" for lv in levels[k])
            print(f"  {v:9s} {k:5s} IoU(%) {line}")
    print(f"[完成] 结果写入 {args.output_dir}")


if __name__ == "__main__":
    main()
