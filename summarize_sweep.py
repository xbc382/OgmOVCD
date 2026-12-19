"""
summarize_sweep.py —— 把 run_param_sweep.py 的 CSV 汇总成对照表

用法：
    python summarize_sweep.py result/sweep_LEVIR_test/param_sweep.csv [更多 csv ...]

输出：每个参数一行（默认值 / 最优值 / 两者 IoU / 变化量），以及 Markdown 表格。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List

# 各参数的默认值（与代码默认配置一致）
DEFAULTS: Dict[str, str] = {
    "candidate.dedup": "True",
    "candidate.dbscan": "True",
    "candidate.containment_thresh": "0.8",
    "candidate.nms_iou_thresh": "0.6",
    "candidate.dbscan_eps": "0.3",
    "candidate.dbscan_min_samples": "3",
    "candidate.dbscan_position_weight": "0.5",
    "candidate.outlier_area_ratio": "0.2",
    "candidate.outlier_aspect_ratio": "2.5",
    "candidate.outlier_compact_ratio": "0.5",
    "candidate.outlier_keep_score": "0.8",
    "matching.feature_weight": "0.25",
    "matching.position_weight": "0.25",
    "matching.overlap_weight": "0.5",
    "matching.dynamic_weights": "True",
    "matching.dynamic_delta": "0.1",
    "matching.dynamic_area_scale": "4.0",
    "matching.dynamic_aspect_scale": "2.0",
    "matching.position_norm": "object",
    "matching.position_radius_factor": "1.0",
    "matching.overlap_mode": "conditional",
    "matching.iou_upper": "0.75",
    "matching.containment_lower": "0.85",
    "matching.area_ratio_lower": "0.5",
    "matching.matching": "sinkhorn",
    "matching.temperature": "0.05",
    "matching.sinkhorn_iters": "100",
    "matching.dustbin": "True",
    "matching.dustbin_score": "0.5",
    "matching.match_threshold": "0.5",
    "matching.assignment": "one_to_many",
    "graph.graph_steps": "relax+cover+noise",
    "graph.adjacency_factor": "6.0",
    "graph.max_neighbors": "8",
    "graph.min_neighbors": "2",
    "graph.shift_tolerance": "0.3",
    "graph.shift_spread_floor": "2.0",
    "graph.relaxed_ratio": "0.5",
    "graph.relaxed_min": "0.35",
    "graph.relaxed_mutual_best": "True",
    "graph.cover_ratio": "0.7",
    "graph.noise_area_ratio": "0.0002",
    "graph.noise_small_relative": "0.1",
    "graph.noise_score_thresh": "0.7",
    "second.second_order_weight": "0.0",
    "second.second_order_iters": "3",
    "second.second_order_scale": "1.0",
    "second.second_order_symmetric": "True",
    "second.second_order_neighbors": "8",
    "second.second_order_adjacency_factor": "6.0",
    "second.second_order_center": "False",
}


def load(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(rows: List[Dict], name: str, path: str) -> None:
    base = next((r for r in rows if r["param"] == "(default)"), None)
    base_iou = float(base["IoU"]) if base else 0.0
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        if r["param"] == "(default)":
            continue
        groups.setdefault(f"{r['module']}.{r['param']}", []).append(r)

    print(f"\n## {name}  （基准 IoU {base_iou:.4f}）\n")
    print("| 参数 | 默认 | 默认 IoU | 最优 | 最优 IoU | ΔIoU |")
    print("|---|---|---|---|---|---|")
    best = {}
    for key, rs in groups.items():
        default_v = DEFAULTS.get(key, "")
        d_row = next((r for r in rs if r["value"] == default_v), None)
        d_iou = float(d_row["IoU"]) if d_row else base_iou
        b_row = max(rs, key=lambda r: float(r["IoU"]))
        b_iou = float(b_row["IoU"])
        best[key] = {"value": b_row["value"], "IoU": b_iou, "default": default_v,
                     "default_IoU": d_iou, "delta": b_iou - d_iou}
        flag = "**" if b_iou - d_iou > 0.002 else ""
        print(f"| {key} | {default_v} | {d_iou:.4f} | {flag}{b_row['value']}{flag} | "
              f"{b_iou:.4f} | {b_iou - d_iou:+.4f} |")
    out = os.path.splitext(path)[0] + ".summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"baseline_IoU": base_iou, "best": best}, f, ensure_ascii=False, indent=2)
    print(f"\n[写入] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    args = ap.parse_args()
    for path in args.csv:
        summarize(load(path), os.path.dirname(path) or path, path)


if __name__ == "__main__":
    main()
