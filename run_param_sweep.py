"""
run_param_sweep.py —— 单因素（OAT）参数扫描

对每个模块的每个参数单独扫描（其余参数保持默认），在缓存的候选节点上评估，
输出每个取值的 IoU / F1 / Precision / Recall。

设计要点
  1. 候选节点从 NodeCache 读取一次，后续所有配置复用，不重复跑 SAM 3；
  2. 候选优化参数会改变节点集合，因此"候选类"参数每组取值都要重新 prepare；
     匹配 / 结构校验 / 二阶项参数共用同一次 prepare 的结果；
  3. 注意：dbscan_refine 会改写 node.outlier，所以不能同时保留多份 prepare 结果，
     必须"准备一份 → 立刻评估完共享该候选配置的所有取值 → 再换下一份"。

用法示例
  python run_param_sweep.py --data-root /root/autodl-tmp/LEVIR-CD --mode test \\
      --prompts building --sam3-ckpt ./sam3/model/sam3.pt \\
      --cache-dir ./cache/LEVIR-CD_test --output-dir ./result/sweep_LEVIR_test

  # 只扫某些模块：--modules candidate matching graph second
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from candidate_opt import CandidateConfig
from core import MatchConfig
from graph_check import GraphCheckConfig, with_steps
from pipeline import GraphCDPipeline
from run_graph_cd import (
    add_candidate_args,
    add_data_args,
    add_flow_args,
    add_graph_args,
    add_matching_args,
    add_sam3_args,
    build_dataset,
    candidate_config_from_args,
    graph_config_from_args,
    match_config_from_args,
)

# ═════════════════════════════════════════════════════════════════════════════
# 指标
# ═════════════════════════════════════════════════════════════════════════════


def _metrics(tp: int, fp: int, fn: int) -> Dict[str, float]:
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {"IoU": iou, "F1": f1, "Precision": prec, "Recall": rec}


def evaluate(pairs, pipeline, cand, match, graph, prepared=None) -> Dict[str, float]:
    tp = fp = fn = 0
    for i, p in enumerate(pairs):
        if prepared is None:
            groups, cinfo = pipeline.prepare(p["na"], p["nb"], p["shape"], cand)
        else:
            groups, cinfo = prepared[i]
        out = pipeline.match_prepared(groups, p["shape"], match, graph, cinfo.stats)
        pred = out.change_map.astype(bool)
        gt = p["gt"]
        tp += int(np.count_nonzero(pred & gt))
        fp += int(np.count_nonzero(pred & ~gt))
        fn += int(np.count_nonzero(~pred & gt))
    return _metrics(tp, fp, fn)


def prepare_all(pairs, pipeline, cand) -> List:
    out = []
    for p in pairs:
        groups, cinfo = pipeline.prepare(p["na"], p["nb"], p["shape"], cand)
        out.append((groups, cinfo))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# 扫描表
# ═════════════════════════════════════════════════════════════════════════════


def build_specs(m: MatchConfig, c: CandidateConfig, g: GraphCheckConfig):
    """返回 [(module, param, values, kind, maker)]。

    kind = "candidate"：取值改变候选集合，需要重新 prepare；
    kind = "match"/"graph"：共用同一次 prepare 的结果。
    maker(value) -> (cand, match, graph)
    """
    C = lambda **kw: lambda v: (replace(c, **{kw["k"]: v}), m, g)
    M = lambda k: lambda v: (c, replace(m, **{k: v}), g)
    G = lambda k: lambda v: (c, m, replace(g, **{k: v}))

    def steps_maker(v):
        return c, m, with_steps(g, [] if "none" in v else v)

    def alpha_maker(a):        # 保持 α+β+γ=1，且 β:γ = 0.25:0.5
        rest = 1.0 - a
        return c, replace(m, feature_weight=a, position_weight=rest / 3.0, overlap_weight=rest * 2 / 3), g

    def beta_maker(b):         # 保持 α:γ = 0.25:0.5
        rest = 1.0 - b
        return c, replace(m, position_weight=b, feature_weight=rest / 3.0, overlap_weight=rest * 2 / 3), g

    def gamma_maker(gm):       # 保持 α:β = 1:1
        rest = 1.0 - gm
        return c, replace(m, overlap_weight=gm, feature_weight=rest / 2.0, position_weight=rest / 2.0), g

    specs = [
        # ── 候选掩码优化 ────────────────────────────────────────────────
        ("candidate", "dedup", [True, False], "candidate", C(k="dedup")),
        ("candidate", "dbscan", [True, False], "candidate", C(k="dbscan")),
        ("candidate", "containment_thresh", [0.6, 0.7, 0.8, 0.9], "candidate", C(k="containment_thresh")),
        ("candidate", "nms_iou_thresh", [0.4, 0.5, 0.6, 0.7, 0.8], "candidate", C(k="nms_iou_thresh")),
        ("candidate", "dbscan_eps", [0.15, 0.2, 0.3, 0.45, 0.6], "candidate", C(k="dbscan_eps")),
        ("candidate", "dbscan_min_samples", [2, 3, 4, 5], "candidate", C(k="dbscan_min_samples")),
        ("candidate", "dbscan_position_weight", [0.0, 0.25, 0.5, 0.75, 1.0], "candidate", C(k="position_weight")),
        ("candidate", "outlier_area_ratio", [0.1, 0.2, 0.35, 0.5], "candidate", C(k="small_area_ratio")),
        ("candidate", "outlier_aspect_ratio", [1.5, 2.0, 2.5, 3.0], "candidate", C(k="long_aspect_ratio")),
        ("candidate", "outlier_compact_ratio", [0.3, 0.5, 0.7], "candidate", C(k="low_compact_ratio")),
        ("candidate", "outlier_keep_score", [0.6, 0.7, 0.8, 0.9], "candidate", C(k="keep_score_thresh")),
        # ── 三要素权重 / 动态权重 ────────────────────────────────────────
        ("matching", "feature_weight", [0.0, 0.1, 0.2, 0.25, 0.35, 0.5], "match", alpha_maker),
        ("matching", "position_weight", [0.0, 0.1, 0.2, 0.25, 0.35, 0.5], "match", beta_maker),
        ("matching", "overlap_weight", [0.2, 0.35, 0.5, 0.6, 0.75, 0.9], "match", gamma_maker),
        ("matching", "dynamic_weights", [True, False], "match", M("dynamic_weights")),
        ("matching", "dynamic_delta", [0.0, 0.05, 0.1, 0.15, 0.2, 0.3], "match", M("dynamic_delta")),
        ("matching", "dynamic_area_scale", [2.0, 3.0, 4.0, 6.0, 8.0], "match", M("dynamic_area_scale")),
        ("matching", "dynamic_aspect_scale", [1.5, 2.0, 3.0, 4.0], "match", M("dynamic_aspect_scale")),
        # ── 位置 / 重叠度 ───────────────────────────────────────────────
        ("matching", "position_norm", ["object", "diag"], "match", M("position_norm")),
        ("matching", "position_radius_factor", [0.5, 0.75, 1.0, 1.5, 2.0, 3.0], "match", M("position_radius_factor")),
        ("matching", "overlap_mode", ["conditional", "iou", "max"], "match", M("overlap_mode")),
        ("matching", "iou_upper", [0.5, 0.6, 0.7, 0.75, 0.8, 0.9], "match", M("iou_upper")),
        ("matching", "containment_lower", [0.7, 0.8, 0.85, 0.9, 0.95], "match", M("containment_lower")),
        ("matching", "area_ratio_lower", [0.0, 0.2, 0.3, 0.5, 0.7], "match", M("area_ratio_lower")),
        # ── Sinkhorn / 匹配方法 / 阈值 ──────────────────────────────────
        ("matching", "matching", ["sinkhorn", "hungarian_dustbin", "greedy", "hungarian", "direct"], "match", M("matching")),
        ("matching", "temperature", [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], "match", M("temperature")),
        ("matching", "sinkhorn_iters", [20, 50, 100, 200], "match", M("sinkhorn_iters")),
        ("matching", "dustbin", [True, False], "match", M("use_dustbin")),
        ("matching", "dustbin_score", [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7], "match", M("dustbin_score")),
        ("matching", "match_threshold", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], "match", M("match_threshold")),
        ("matching", "assignment", ["one_to_many", "greedy", "hungarian", "mutual"], "match", M("assignment")),
        # ── 图结构一致性校验 ────────────────────────────────────────────
        ("graph", "graph_steps", [["none"], ["relax"], ["cover"], ["noise"], ["relax", "cover"],
                                  ["relax", "noise"], ["cover", "noise"], ["relax", "cover", "noise"]],
         "graph", steps_maker),
        ("graph", "adjacency_factor", [2.0, 3.0, 4.0, 6.0, 8.0, 10.0], "graph", G("adjacency_factor")),
        ("graph", "max_neighbors", [2, 4, 6, 8, 12], "graph", G("max_neighbors")),
        ("graph", "min_neighbors", [1, 2, 3, 4], "graph", G("min_neighbors")),
        ("graph", "shift_tolerance", [0.2, 0.3, 0.5, 0.8, 1.0], "graph", G("shift_tolerance")),
        ("graph", "shift_spread_floor", [0.0, 1.0, 2.0, 4.0, 8.0], "graph", G("shift_spread_floor")),
        ("graph", "relaxed_ratio", [0.2, 0.3, 0.5, 0.7, 0.9], "graph", G("relaxed_ratio")),
        ("graph", "relaxed_min", [0.2, 0.35, 0.5], "graph", G("relaxed_min")),
        ("graph", "relaxed_mutual_best", [True, False], "graph", G("relaxed_mutual_best")),
        ("graph", "cover_ratio", [0.5, 0.6, 0.7, 0.8, 0.9], "graph", G("cover_ratio")),
        ("graph", "noise_area_ratio", [0.0001, 0.0002, 0.0005, 0.001], "graph", G("noise_area_ratio")),
        ("graph", "noise_small_relative", [0.05, 0.1, 0.2, 0.3], "graph", G("noise_small_relative")),
        ("graph", "noise_score_thresh", [0.5, 0.6, 0.7, 0.8, 0.9], "graph", G("noise_score_thresh")),
        # ── 二阶项（邻域相对位移一致性）─────────────────────────────────
        ("second", "second_order_weight", [0.0, 0.1, 0.2, 0.3, 0.5, 0.8], "match", M("second_order_weight")),
        ("second", "second_order_iters", [1, 2, 3, 5], "match", M("second_order_iters")),
        ("second", "second_order_scale", [0.5, 0.75, 1.0, 1.5, 2.0], "match", M("second_order_scale")),
        ("second", "second_order_symmetric", [True, False], "match", M("second_order_symmetric")),
        ("second", "second_order_neighbors", [4, 6, 8, 12], "match", M("second_order_neighbors")),
        ("second", "second_order_adjacency_factor", [3.0, 4.0, 6.0, 8.0], "match", M("second_order_adjacency_factor")),
        ("second", "second_order_center", [True, False], "match", M("second_order_center")),
    ]
    # 二阶项的前 6 个参数只有在 λ>0 时才有意义：扫描时以 λ=0.3 为底
    return specs


def _fmt(v) -> str:
    if isinstance(v, (list, tuple)):
        return "+".join(map(str, v))
    return str(v)


# ═════════════════════════════════════════════════════════════════════════════
# 主流程
# ═════════════════════════════════════════════════════════════════════════════


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="单因素参数扫描（OAT）")
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p, with_visualize=False)
    g = p.add_argument_group("扫描")
    g.add_argument("--modules", nargs="+", default=["candidate", "matching", "graph", "second"],
                   choices=["candidate", "matching", "graph", "second"])
    g.add_argument("--second-base", type=float, default=0.3,
                   help="扫描二阶项其余参数时的 λ 基准值")
    p.set_defaults(output_dir="./result/param_sweep", eval=True)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    base_c = candidate_config_from_args(args)
    base_m = match_config_from_args(args)
    base_g = graph_config_from_args(args)

    pipeline = GraphCDPipeline(
        sam3_checkpoint=args.sam3_ckpt,
        prompts=args.prompts,
        match_cfg=base_m,
        candidate_cfg=base_c,
        graph_cfg=base_g,
        device=args.device,
        resolution=args.resolution,
        window_size=args.window_size, window_stride=args.window_stride,
        merge_iou=args.merge_iou, merge_containment=args.merge_containment,
        merge_prompts=args.merge_prompts,
        confidence_threshold=args.confidence_threshold,
        feature_key=args.feature_key,
        flow=args.binary_keyword_flow,
        cache_dir=args.cache_dir,
    )

    ds = build_dataset(args, return_binary=True, return_semantic=False)
    print(f"[扫描] {len(ds)} 对影像，读取缓存 …", flush=True)
    pairs = []
    for idx in range(len(ds)):
        name = ds.get_mask_name(idx)
        sample = ds[idx]
        img_a, img_b, gt = sample[0], sample[1], sample[2]
        na, nb = pipeline.get_raw_nodes(img_a, img_b, name)
        pairs.append({"name": name, "shape": img_a.shape[:2], "na": na, "nb": nb,
                      "gt": np.asarray(gt).astype(bool)})
    print("[扫描] 全部候选已加载", flush=True)

    base_metrics = evaluate(pairs, pipeline, base_c, base_m, base_g,
                            prepared=prepare_all(pairs, pipeline, base_c))
    print(f"[基准] {base_metrics}", flush=True)

    specs = [s for s in build_specs(base_m, base_c, base_g) if s[0] in args.modules]

    rows = [{"module": "baseline", "param": "(default)", "value": "", **base_metrics}]
    # ── 候选类参数：每个取值都重新 prepare ───────────────────────────────
    for module, param, values, kind, maker in specs:
        if kind != "candidate":
            continue
        for v in values:
            cand, match, graph = maker(v)
            m = evaluate(pairs, pipeline, cand, match, graph, prepared=None)
            rows.append({"module": module, "param": param, "value": _fmt(v), **m})
            print(f"[cand] {param}={_fmt(v)}  IoU={m['IoU']:.4f}  F1={m['F1']:.4f}", flush=True)

    # ── 匹配 / 结构校验 / 二阶项：共用同一份 prepare ─────────────────────
    prepared = prepare_all(pairs, pipeline, base_c)
    for module, param, values, kind, maker in specs:
        if kind == "candidate":
            continue
        for v in values:
            cand, match, graph = maker(v)
            match = self_consistent(match, param, args)
            m = evaluate(pairs, pipeline, cand, match, graph, prepared=prepared)
            rows.append({"module": module, "param": param, "value": _fmt(v), **m})
            print(f"[{module}] {param}={_fmt(v)}  IoU={m['IoU']:.4f}  F1={m['F1']:.4f}", flush=True)

    path = os.path.join(args.output_dir, "param_sweep.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["module", "param", "value", "IoU", "F1", "Precision", "Recall"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r.get(k), float) else r.get(k, ""))
                        for k in w.fieldnames})

    # ── 每个参数的最优取值 ────────────────────────────────────────────────
    best: Dict[str, Dict] = {}
    for r in rows:
        if r["module"] == "baseline":
            continue
        key = f"{r['module']}.{r['param']}"
        if key not in best or r["IoU"] > best[key]["IoU"]:
            best[key] = {"value": r["value"], "IoU": r["IoU"], "F1": r["F1"]}
    summary = {"baseline": base_metrics, "best_per_param": best,
               "note": "单因素扫描：每个参数单独变化，其余为默认值；IoU 为像素级累计混淆矩阵"}
    with open(os.path.join(args.output_dir, "param_sweep_best.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[完成] {path}", flush=True)
    for k, v in best.items():
        print(f"  {k:42s} best={v['value']:>22s}  IoU={v['IoU']:.4f}", flush=True)


def self_consistent(match: MatchConfig, param: str, args) -> MatchConfig:
    """扫描二阶项其余参数时，若 λ 为 0（默认），临时抬到 --second-base，否则扫不出差异。"""
    if param.startswith("second_order_") and param != "second_order_weight" and match.second_order_weight <= 0:
        return replace(match, second_order_weight=float(args.second_base))
    return match


if __name__ == "__main__":
    main()
