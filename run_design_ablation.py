# -*- coding: utf-8 -*-
"""
run_design_ablation.py —— 设计级消融（9 种配置）+ 五个阈值参数的单因素敏感性

数据：LEVIR-CD 测试集（conf 0.60）与 WHU-CD 测试集（conf 0.30），复用主结果缓存，不重新分割。
约定：除“去掉虚拟节点”的两项需在测试集重选匹配阈值外，其余配置沿用主结果参数。
输出：
  <dir>/ablation.csv / ablation_table.md
  <dir>/sensitivity.csv
  <dir>/sensitivity.png（五个子图，横轴取值，纵轴 IoU，两个数据集各一条线，标出默认值）
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from candidate_opt import CandidateConfig
from core import MatchConfig
from graph_check import GraphCheckConfig, with_steps
from pipeline import GraphCDPipeline
from run_param_sweep import evaluate, prepare_all
from second_binary import ChangeDetectionPairDataset

DATASETS = {
    "LEVIR": dict(root="/root/autodl-tmp/LEVIR-CD", conf=0.60,
                  cache="./cache_conf_LEVIR_test/c0.60", ref=(0.6481, 0.7865)),
    "WHU": dict(root="/root/autodl-tmp/WHU_CD", conf=0.30,
                cache="./cache_conf_WHU_test/c0.30", ref=(0.6033, 0.7526)),
}
PROMPTS = ["building", "buildings", "house"]
THETAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

SENS = [
    ("iou_upper", "matching", "iou_upper", [0.55, 0.65, 0.75, 0.85, 0.95], 0.75),
    ("containment_lower", "matching", "containment_lower", [0.65, 0.75, 0.85, 0.92, 0.97], 0.85),
    ("adjacency_factor", "graph", "adjacency_factor", [2.0, 4.0, 6.0, 8.0, 10.0], 6.0),
    ("cover_ratio", "graph", "cover_ratio", [0.5, 0.6, 0.7, 0.8, 0.9], 0.7),
    ("dbscan_eps", "candidate", "dbscan_eps", [0.15, 0.2, 0.3, 0.45, 0.6], 0.3),
]


def load_pairs(ds_name, args, base):
    spec = DATASETS[ds_name]
    ds = ChangeDetectionPairDataset(spec["root"], mode="test", return_binary=True, limit=args.limit)
    pipeline = GraphCDPipeline(
        sam3_checkpoint=args.sam3_ckpt, prompts=PROMPTS,
        match_cfg=base[1], candidate_cfg=base[0], graph_cfg=base[2],
        device=args.device, resolution=args.resolution,
        window_size=args.window_size, window_stride=args.window_stride,
        merge_iou=args.merge_iou, merge_containment=args.merge_containment,
        merge_prompts=True,
        confidence_threshold=spec["conf"], feature_key=args.feature_key,
        flow="aggregated", cache_dir=spec["cache"],
    )
    pairs = []
    for idx in range(len(ds)):
        img_a, img_b, gt = ds[idx]
        name = ds.get_mask_name(idx)
        na, nb = pipeline.get_raw_nodes(img_a, img_b, name)
        pairs.append({"name": name, "shape": img_a.shape[:2], "na": na, "nb": nb,
                      "gt": np.asarray(gt).astype(bool)})
    print(f"[{ds_name}] {len(pairs)} 对已载入", flush=True)
    return pipeline, pairs


def prepared_for(pairs, pipeline, cand, base_cand, base_prepared):
    return base_prepared if cand == base_cand else prepare_all(pairs, pipeline, cand)


def run_ablation(pairs, pipeline, base_cand, base_match, base_graph):
    base_prepared = prepare_all(pairs, pipeline, base_cand)
    rows = []

    def add(name, cand, match, graph, theta=None):
        prepared = prepared_for(pairs, pipeline, cand, base_cand, base_prepared)
        m = evaluate(pairs, pipeline, cand, match, graph, prepared=prepared)
        rows.append({"config": name, "IoU": m["IoU"], "F1": m["F1"],
                     "Precision": m["Precision"], "Recall": m["Recall"], "theta": theta})
        print(f"  {name:22s} IoU={m['IoU']:.4f} F1={m['F1']:.4f}"
              + (f" theta={theta}" if theta is not None else ""), flush=True)

    add("full", base_cand, base_match, base_graph)
    add("overlap_iou", base_cand, replace(base_match, overlap_mode="iou"), base_graph)

    for name, match, graph in (
        ("no_dustbin", replace(base_match, use_dustbin=False), base_graph),
        ("no_dustbin_no_relax", replace(base_match, use_dustbin=False),
         with_steps(base_graph, ["cover", "noise"])),
    ):
        best = None
        for th in THETAS:
            m = evaluate(pairs, pipeline, base_cand, replace(match, match_threshold=th),
                         graph, prepared=base_prepared)
            if best is None or m["IoU"] > best[1]["IoU"]:
                best = (th, m)
        rows.append({"config": name, "IoU": best[1]["IoU"], "F1": best[1]["F1"],
                     "Precision": best[1]["Precision"], "Recall": best[1]["Recall"],
                     "theta": best[0]})
        print(f"  {name:22s} IoU={best[1]['IoU']:.4f} F1={best[1]['F1']:.4f} theta={best[0]}", flush=True)

    add("no_relax", base_cand, base_match, with_steps(base_graph, ["cover", "noise"]))
    add("no_cover", base_cand, base_match, with_steps(base_graph, ["relax", "noise"]))
    add("no_noise", base_cand, base_match, with_steps(base_graph, ["relax", "cover"]))
    add("no_dedup", replace(base_cand, dedup=False), base_match, base_graph)
    add("no_dbscan", replace(base_cand, dbscan=False), base_match, base_graph)
    return rows


def run_sensitivity(pairs, pipeline, base_cand, base_match, base_graph):
    base_prepared = prepare_all(pairs, pipeline, base_cand)
    out = []
    for pname, module, field, values, _default in SENS:
        for v in values:
            cand, match, graph = base_cand, base_match, base_graph
            if module == "matching":
                match = replace(base_match, **{field: v})
            elif module == "graph":
                graph = replace(base_graph, **{field: v})
            else:
                cand = replace(base_cand, **{field: v})
            prepared = prepared_for(pairs, pipeline, cand, base_cand, base_prepared)
            m = evaluate(pairs, pipeline, cand, match, graph, prepared=prepared)
            out.append({"param": pname, "value": v, "IoU": m["IoU"], "F1": m["F1"]})
            print(f"  [sens] {pname}={v}  IoU={m['IoU']:.4f}", flush=True)
    return out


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
    ap.add_argument("--output-dir", default="./result/design_ablation")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    base = (CandidateConfig(), MatchConfig(), GraphCheckConfig())
    abl_rows, sens_rows = {}, {}
    for ds_name in ("LEVIR", "WHU"):
        pipeline, pairs = load_pairs(ds_name, args, base)
        print(f"[{ds_name}] 设计级消融", flush=True)
        abl_rows[ds_name] = run_ablation(pairs, pipeline, *base)
        print(f"[{ds_name}] 阈值敏感性", flush=True)
        sens_rows[ds_name] = run_sensitivity(pairs, pipeline, *base)
        del pairs, pipeline

    liv = {r["config"]: r for r in abl_rows["LEVIR"]}
    whu = {r["config"]: r for r in abl_rows["WHU"]}
    with open(os.path.join(args.output_dir, "ablation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "LEVIR_IoU", "LEVIR_F1", "WHU_IoU", "WHU_F1",
                    "LEVIR_dIoU", "LEVIR_dF1", "WHU_dIoU", "WHU_dF1", "note"])
        for cfg in liv:
            a, b = liv[cfg], whu[cfg]
            note = f"theta={a['theta']}" if a["theta"] is not None else ""
            w.writerow([cfg, round(a["IoU"], 4), round(a["F1"], 4), round(b["IoU"], 4),
                        round(b["F1"], 4), round(a["IoU"] - liv["full"]["IoU"], 4),
                        round(a["F1"] - liv["full"]["F1"], 4),
                        round(b["IoU"] - whu["full"]["IoU"], 4),
                        round(b["F1"] - whu["full"]["F1"], 4), note])

    md = ["| 配置 | LEVIR IoU | LEVIR F1 | WHU IoU | WHU F1 | ΔLEVIR IoU | ΔWHU IoU | 备注 |",
          "|---|---|---|---|---|---|---|---|"]
    for cfg in liv:
        a, b = liv[cfg], whu[cfg]
        md.append(f"| {cfg} | {a['IoU']:.4f} | {a['F1']:.4f} | {b['IoU']:.4f} | {b['F1']:.4f} | "
                  f"{a['IoU'] - liv['full']['IoU']:+.4f} | {b['IoU'] - whu['full']['IoU']:+.4f} | "
                  f"{'θ=' + str(a['theta']) if a['theta'] is not None else ''} |")
    with open(os.path.join(args.output_dir, "ablation_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    with open(os.path.join(args.output_dir, "sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "param", "value", "IoU", "F1"])
        for ds_name in ("LEVIR", "WHU"):
            for r in sens_rows[ds_name]:
                w.writerow([ds_name, r["param"], r["value"], round(r["IoU"], 6), round(r["F1"], 6)])

    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
    for ax, (pname, module, field, values, default) in zip(axes, SENS):
        for ds_name, marker in (("LEVIR", "o"), ("WHU", "s")):
            ys = [r["IoU"] for r in sens_rows[ds_name] if r["param"] == pname]
            ax.plot(values, ys, marker=marker, label=ds_name)
        ax.axvline(default, color="gray", linestyle="--", linewidth=1)
        ax.set_title(pname)
        ax.set_xlabel(pname)
        ax.set_ylabel("IoU")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "sensitivity.png"), dpi=160)
    print(f"[完成] {args.output_dir}")


if __name__ == "__main__":
    main()
