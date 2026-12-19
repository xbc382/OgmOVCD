"""
run_shift_robustness.py —— T2 时相整体配准偏移的鲁棒性测试（审稿意见 10）

═══════════════════════════════════════════════════════════════════════════════
做法
═══════════════════════════════════════════════════════════════════════════════
对后一时相（T2）施加整体平移 (dx, dy)，前一时相与标签不变，比较各方法的指标随偏移量的下降。

--shift-target masks（默认，快，不需要 GPU）
    平移缓存中的 T2 候选掩码并重算质心与面积（特征、置信度、提示词不变），不重跑 SAM 3。
    只考察“候选掩码优化 + 匹配 + 结构校验”对配准误差的敏感性，
    相当于假设 SAM 3 在偏移后的影像上得到完全相同的分割。
--shift-target image（完整流程，需要 GPU）
    平移 T2 影像后重新运行 SAM 3；每个 (dx, dy) 的 T2 候选单独缓存在
    <cache-dir>/shift_dx{dx}_dy{dy}/，T1 候选复用 <cache-dir>。
    耗时约为一次完整推理的 (偏移量个数 × 方向数) 倍。
平移后移出画面的部分丢弃，移入的空白区域填 0（两种模式一致）。

评估区域：去掉影像四周宽度为 max(偏移量) 的边框，所有偏移量使用同一区域，指标可直接比较；
    标签保持 T1 坐标（与真实场景一致：标签按参考影像标注）。因此 T2 一侧的新增目标本身
    会与标签错开 dx、dy，这部分误差对所有方法相同，比较的是各方法相对于 0 偏移的下降幅度。
方向 --directions：
    axis4（默认）  +x、−x、+y、−y 四个方向，指标为四个方向的像素累计
    diag4          四个对角方向（每个分量都平移 s，欧氏距离为 s·√2）
    x / y / diag   单一方向（+x / +y / 右下）
偏移量 --shifts：每个分量的像素数（默认 0 1 2 3 4 6 8）。

对比方法 --variants（默认 full static diag nograph baseline）：
    full      完整方法（当前命令行参数）
    static    固定权重（关闭动态权重）
    diag      位置相似度按影像对角线归一化（原稿式(3)）
    iou       重叠度只用 IoU
    nograph   关闭图结构一致性校验
    nocand    关闭候选掩码优化（去重 + DBSCAN）
    baseline  IoU 直接比较的 Baseline（run_iou_cd.py 的规则；--baseline-rule、--iou-same-threshold）

═══════════════════════════════════════════════════════════════════════════════
输出（<output-dir>/）
═══════════════════════════════════════════════════════════════════════════════
    shift_results.csv     每个 (方法, 偏移量) 的 IoU / F1 / Precision / Recall，及相对 0 偏移的下降
    iou_vs_shift.png      x = 偏移量 (px)，y = IoU，每个方法一条线
    f1_vs_shift.png
    run_config.json

示例（LEVIR-CD 测试集，与正式实验共用缓存）
  python run_shift_robustness.py --data-root /root/autodl-tmp/LEVIR-CD --mode test --prompts building \\
      --sam3-ckpt /root/autodl-tmp/sam3_graph/sam3/model/sam3.pt --cache-dir ./cache/LEVIR-CD_test \\
      --output-dir ./result/shift_LEVIR --eval
  # 完整流程（重新跑 SAM 3），建议先少量样本、少量偏移试跑
  ... --shift-target image --shifts 0 2 4 8 --directions x --limit 20
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import plot_utils as pu
from candidate_opt import CandidateConfig
from graph_check import with_steps as graph_with_steps
from models import Node
from pipeline import NodeCache, build_match_groups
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
from run_iou_cd import iou_change_map
from utils_eval import Evaluator, binary_metrics

DIRECTIONS = {
    "axis4": [(1, 0), (-1, 0), (0, 1), (0, -1)],
    "diag4": [(1, 1), (-1, 1), (1, -1), (-1, -1)],
    "x": [(1, 0)],
    "y": [(0, 1)],
    "diag": [(1, 1)],
}
VARIANTS = ("full", "static", "diag", "iou", "nograph", "nocand", "baseline", "second")
VARIANT_LABELS = {
    "full": "OgmOVCD (full)",
    "static": "Fixed weights",
    "diag": "Position: image-diagonal norm.",
    "iou": "Overlap: plain IoU",
    "nograph": "No structure check",
    "nocand": "No candidate refinement",
    "baseline": "IoU baseline",
    "second": "2nd-order (neighbour shift)",
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="T2 配准偏移鲁棒性测试（审稿意见 10）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p, with_visualize=False)
    g = p.add_argument_group("配准偏移")
    g.add_argument("--shifts", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8], help="每个分量的平移像素数")
    g.add_argument("--directions", choices=list(DIRECTIONS), default="axis4")
    g.add_argument("--shift-target", choices=["masks", "image"], default="masks",
                   help="masks：平移缓存的 T2 候选掩码；image：平移 T2 影像后重跑 SAM 3")
    g.add_argument("--variants", nargs="+", choices=VARIANTS,
                   default=["full", "static", "diag", "nograph", "baseline"])
    g.add_argument("--baseline-rule", choices=["symdiff", "object"], default="object",
                   help="Baseline 未配对掩码的出图规则（object 与主方法一致）")
    g.add_argument("--iou-same-threshold", type=float, default=0.7, help="Baseline：IoU 大于该值视为同一对象")
    g.add_argument("--second-order-variant-weight", type=float, default=0.3,
                   help="variants 中 second（二阶项）使用的 λ")
    p.set_defaults(output_dir="./result/shift_robustness", eval=True)
    return p.parse_args(argv)


# ─────────────────────────────────────────────────────────────────────────────
# 平移
# ─────────────────────────────────────────────────────────────────────────────


def shift_array(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """整体平移（dx 向右、dy 向下为正），移出部分丢弃，移入部分填 0。"""
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape[:2]
    out = np.zeros_like(arr)
    if abs(dx) >= w or abs(dy) >= h:
        return out
    out[max(dy, 0): h + min(dy, 0), max(dx, 0): w + min(dx, 0)] = \
        arr[max(-dy, 0): h - max(dy, 0), max(-dx, 0): w - max(dx, 0)]
    return out


def shift_node(node: Node, dx: int, dy: int) -> Optional[Node]:
    """平移一个候选：新建 Node（不继承几何缓存与 outlier 标记），掩码移出画面则返回 None。"""
    mask = shift_array(node.mask, dx, dy)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return Node(node.node_id, node.time, node.label, mask, node.score,
                (float(xs.mean()), float(ys.mean())), int(xs.size), node.feat)


# ─────────────────────────────────────────────────────────────────────────────
# 方法
# ─────────────────────────────────────────────────────────────────────────────


def build_variants(names: Sequence[str], pipeline, second_weight: float = 0.3) -> Dict[str, Dict]:
    """每个方法的 (候选优化配置, 匹配配置, 结构校验配置)；baseline 单独处理。"""
    m, c, g = pipeline.match_cfg, pipeline.candidate_cfg, pipeline.graph_cfg
    table = {
        "full": (c, m, g),
        "static": (c, replace(m, dynamic_weights=False), g),
        "diag": (c, replace(m, position_norm="diag"), g),
        "iou": (c, replace(m, overlap_mode="iou"), g),
        "nograph": (c, m, graph_with_steps(g, [])),
        "nocand": (replace(c, dedup=False, dbscan=False), m, g),
        "second": (c, replace(m, second_order_weight=float(second_weight)), g),
    }
    out = {}
    for name in names:
        if name == "baseline":
            out[name] = {"baseline": True, "cand": CandidateConfig(dedup=False, dbscan=False)}
        else:
            cand, match, graph = table[name]
            out[name] = {"baseline": False, "cand": cand, "match": match, "graph": graph}
    return out


def _cand_key(cfg: CandidateConfig) -> Tuple:
    return tuple(sorted(cfg.to_dict().items()))


def run_variants(pipeline, variants, nodes_a, nodes_b, shape, args) -> Dict[str, np.ndarray]:
    """在一组 (T1, 已平移的 T2) 候选上运行全部方法，返回各方法的变化图。

    候选掩码优化会在节点上写入 outlier 标记（动态权重依赖它），因此按候选优化配置分组：
    每组先做一次候选优化，紧接着运行该组的全部方法，再处理下一组。
    """
    out: Dict[str, np.ndarray] = {}
    by_cand: Dict[Tuple, List[str]] = {}
    for name, v in variants.items():
        by_cand.setdefault((_cand_key(v["cand"]), v["baseline"]), []).append(name)
    for (_, is_baseline), names in by_cand.items():
        cand = variants[names[0]]["cand"]
        if is_baseline:
            groups, _ = build_match_groups(nodes_a, nodes_b, args.prompts, cand, shape, flow="per_class")
            change = np.zeros(shape, dtype=np.uint8)
            for _, na, nb in groups:
                change = np.maximum(change, iou_change_map(na, nb, shape, args.iou_same_threshold, args.baseline_rule))
            for name in names:
                out[name] = change
            continue
        groups, cinfo = pipeline.prepare(nodes_a, nodes_b, shape, cand)
        for name in names:
            v = variants[name]
            res = pipeline.match_prepared(groups, shape, v["match"], v["graph"], cinfo.stats)
            out[name] = res.change_map
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.task_mode != "binary":
        raise ValueError("鲁棒性测试只支持二值任务（--task-mode binary）")
    if not args.eval:
        raise ValueError("鲁棒性测试需要标签（--eval）")
    shifts = sorted({abs(int(s)) for s in args.shifts})
    directions = DIRECTIONS[args.directions]
    margin = max(shifts) if shifts else 0
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.cache_dir:
        args.cache_dir = os.path.join(args.output_dir, "node_cache")

    dataset = build_dataset(args, return_binary=True, return_semantic=False)
    pipeline = build_pipeline(args)
    variants = build_variants(args.variants, pipeline, args.second_order_variant_weight)
    shift_caches: Dict[Tuple[int, int], NodeCache] = {}
    evaluators = {(v, s): Evaluator(num_class=2) for v in variants for s in shifts}
    print(f"[开始] {args.mode} 集 {len(dataset)} 对 | 平移 {args.shift_target} | 偏移 {shifts} px | "
          f"方向 {args.directions} {directions} | 方法 {list(variants)} | 评估区域去掉 {margin} px 边框")

    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        img_a, img_b, gt = dataset[idx]
        h, w = img_a.shape[:2]
        if 2 * margin >= min(h, w):
            raise ValueError(f"最大偏移 {margin} px 过大：影像只有 {h}×{w}")
        crop = (slice(margin, h - margin), slice(margin, w - margin))
        gt_c = gt[crop].astype(int)
        nodes_a, nodes_b = pipeline.get_raw_nodes(img_a, img_b, name=name)
        pipeline._neighbors.clear()  # 邻接缓存只在同一对影像内复用，避免内存随偏移数增长
        for s in shifts:
            for ux, uy in ([(0, 0)] if s == 0 else directions):
                dx, dy = ux * s, uy * s
                if s == 0:
                    nb = nodes_b
                elif args.shift_target == "masks":
                    nb = [x for x in (shift_node(n, dx, dy) for n in nodes_b) if x is not None]
                else:
                    key = (dx, dy)
                    if key not in shift_caches:
                        shift_caches[key] = NodeCache(os.path.join(args.cache_dir, f"shift_dx{dx}_dy{dy}"),
                                                      pipeline.sam3_signature())
                    nb = shift_caches[key].load(name)
                    nb = nb[1] if nb is not None else None
                    if nb is None:
                        nb = pipeline.extract_nodes(shift_array(img_b, dx, dy), "t2")
                        shift_caches[key].save(name, [], nb)
                maps = run_variants(pipeline, variants, nodes_a, nb, (h, w), args)
                for v, change in maps.items():
                    evaluators[(v, s)].add_batch(gt_c, change[crop].astype(int))
        if (idx + 1) % 10 == 0 or idx + 1 == len(dataset):
            print(f"  进度 {idx + 1}/{len(dataset)}")

    # ── 汇总 ──
    rows = []
    metrics = {k: binary_metrics(ev) for k, ev in evaluators.items()}
    for v in variants:
        ref = metrics.get((v, 0), {}) if 0 in shifts else {}
        for s in shifts:
            m = metrics[(v, s)]
            row = {"variant": v, "shift_px": s, "directions": args.directions, "shift_target": args.shift_target,
                   **{k: m.get(k) for k in ("IoU", "F1", "Precision", "Recall")}}
            for k in ("IoU", "F1"):
                r0, cur = ref.get(k), m.get(k)
                row[f"{k}_drop"] = (r0 - cur) if (r0 is not None and cur is not None) else None
            rows.append(row)
    with open(os.path.join(args.output_dir, "shift_results.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    dir_txt = {"axis4": "±x / ±y pooled", "diag4": "4 diagonals pooled", "x": "+x", "y": "+y", "diag": "+x+y"}
    for metric in ("IoU", "F1"):
        series = []
        for v in variants:
            y = [metrics[(v, s)].get(metric) for s in shifts]
            series.append({"label": VARIANT_LABELS[v], "x": shifts,
                           "y": [np.nan if val is None else val * 100 for val in y]})
        fig, ax = pu.plt.subplots(figsize=(6.8, 4.4))
        pu.line_chart(ax, series, "T2 shift per axis (px)", f"{metric} (%)",
                      title=f"Robustness to T2 misregistration ({dir_txt[args.directions]}, "
                            f"{'shifted masks' if args.shift_target == 'masks' else 'shifted image'})")
        ax.set_xticks(shifts)
        pu.save(fig, os.path.join(args.output_dir, f"{metric.lower()}_vs_shift.png"))

    save_run_config(args, args.output_dir, {"num_pairs": len(dataset), "eval_margin_px": margin, "results": rows})
    for v in variants:
        line = " ".join(f"{s}px:{(metrics[(v, s)].get('IoU') or 0) * 100:.2f}" for s in shifts)
        print(f"  {v:9s} IoU(%) {line}")
    print(f"[完成] 结果写入 {args.output_dir}")


if __name__ == "__main__":
    main()
