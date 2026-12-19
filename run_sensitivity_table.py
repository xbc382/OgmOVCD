# -*- coding: utf-8 -*-
"""
run_sensitivity_table.py —— 按论文表 16 的口径，对 7 个阈值参数做单因素敏感性扫描

- 数据：LEVIR-CD 测试集（conf 0.60）、WHU-CD 测试集（conf 0.30），复用主结果缓存。
- 每次只改一个参数，其余保持主结果默认值；每个取值两个数据集各跑一次。
- 候选类参数（dbscan_eps）每个取值都重新做候选优化并立即评估，避免上一次优化写入的
  outlier 标记残留影响下一次评估（否则默认值 0.3 会得到 0.6483 而非主结果 0.6481）。
- 输出：result/design_ablation/sensitivity7.csv

用法：python run_sensitivity_table.py
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace

from candidate_opt import CandidateConfig
from core import MatchConfig
from graph_check import GraphCheckConfig
from run_design_ablation import DATASETS, load_pairs
from run_param_sweep import evaluate, prepare_all

# (名称, 模块, 字段, 扫描取值, 默认值)
SENS = [
    ("iou_upper",         "matching",  "iou_upper",         [0.60, 0.70, 0.75, 0.85, 0.95], 0.75),
    ("containment_lower", "matching",  "containment_lower", [0.70, 0.80, 0.85, 0.90, 0.95], 0.85),
    ("area_ratio_lower",  "matching",  "area_ratio_lower",  [0.30, 0.40, 0.50, 0.60, 0.70], 0.50),
    ("adjacency_factor",  "graph",     "adjacency_factor",  [2, 4, 6, 8, 10],               6.0),
    ("cover_ratio",       "graph",     "cover_ratio",       [0.5, 0.6, 0.7, 0.8, 0.9],     0.70),
    ("relaxed_min",       "graph",     "relaxed_min",       [0.25, 0.30, 0.35, 0.40, 0.45], 0.35),
    ("dbscan_eps",        "candidate", "dbscan_eps",        [0.20, 0.25, 0.30, 0.40, 0.50], 0.30),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam3-ckpt", default="./sam3/model/sam3.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resolution", type=int, default=1008)
    ap.add_argument("--window-size", type=int, default=512)
    ap.add_argument("--window-stride", type=int, default=384)
    ap.add_argument("--merge-iou", type=float, default=0.5)
    ap.add_argument("--merge-containment", type=float, default=0.8)
    ap.add_argument("--feature-key", default="backbone_fpn")
    ap.add_argument("--output", default="./result/design_ablation/sensitivity7.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--datasets", nargs="+", default=["LEVIR", "WHU"], choices=["LEVIR", "WHU"])
    args = ap.parse_args()

    base = (CandidateConfig(), MatchConfig(), GraphCheckConfig())
    rows = []
    for ds_name in args.datasets:
        pipeline, pairs = load_pairs(ds_name, args, base)
        base_cand, base_match, base_graph = base
        base_prepared = prepare_all(pairs, pipeline, base_cand)
        m0 = evaluate(pairs, pipeline, base_cand, base_match, base_graph, prepared=base_prepared)
        print(f"[{ds_name}] 基准 IoU={m0['IoU']:.6f} F1={m0['F1']:.6f}", flush=True)

        # 非候选类参数：共用同一份 base_prepared
        for pname, module, field, values, default in SENS:
            if module == "candidate":
                continue
            for v in values:
                match = replace(base_match, **{field: v}) if module == "matching" else base_match
                graph = replace(base_graph, **{field: v}) if module == "graph" else base_graph
                m = evaluate(pairs, pipeline, base_cand, match, graph, prepared=base_prepared)
                rows.append({"dataset": ds_name, "param": pname, "value": v,
                             "IoU": m["IoU"], "F1": m["F1"]})
                print(f"  {pname}={v}  IoU={m['IoU']:.6f}", flush=True)

        # 候选类参数：每个取值重新 prepare 并立刻评估
        for pname, module, field, values, default in SENS:
            if module != "candidate":
                continue
            for v in values:
                cand = replace(base_cand, **{field: v})
                prepared = prepare_all(pairs, pipeline, cand)
                m = evaluate(pairs, pipeline, cand, base_match, base_graph, prepared=prepared)
                rows.append({"dataset": ds_name, "param": pname, "value": v,
                             "IoU": m["IoU"], "F1": m["F1"]})
                print(f"  {pname}={v}  IoU={m['IoU']:.6f}", flush=True)
                del prepared
        del pairs, pipeline

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "param", "value", "IoU", "F1"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "IoU": round(r["IoU"], 6), "F1": round(r["F1"], 6)})
    print(f"[写入] {args.output}")


if __name__ == "__main__":
    main()
