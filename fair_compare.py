"""
fair_compare.py —— 公平的匹配策略对比

问题：此前"贪心 / 匈牙利"是在相似度 S 上直接分配（无虚拟节点），
而 Sinkhorn 在带虚拟节点的概率 P 上分配，两者同时改变了
  ① 求解算法（贪心 vs 最优传输迭代）
  ② 是否存在虚拟节点（能否主动弃配）
所以无法判断性能差异来自哪里。

本脚本在**完全相同的输入与后处理**下比较四种组合：

  sinkhorn           带虚拟节点，在 P 上分配（原方法）
  hungarian_dustbin  带虚拟节点，在 P 上做精确最大权二分匹配
  hungarian          无虚拟节点，在 S 上分配
  greedy             无虚拟节点，在 S 上贪心分配

候选优化只执行一次（prepare_all），四组配置共用，因此差异只来自匹配模块本身。

用法：
  python fair_compare.py --data-root /root/autodl-tmp/LEVIR-CD --mode val \\
      --prompts building --sam3-ckpt ./sam3/model/sam3.pt \\
      --cache-dir ./cache/LEVIR-CD_val --output result/fair_LEVIR_val.csv
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace

from pipeline import GraphCDPipeline
from run_graph_cd import (
    add_candidate_args, add_data_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args,
    build_dataset, candidate_config_from_args, graph_config_from_args, match_config_from_args,
)
from run_param_sweep import evaluate, prepare_all

METHODS = ("sinkhorn", "hungarian_dustbin", "hungarian", "greedy")


def main() -> None:
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    add_sam3_args(ap)
    add_candidate_args(ap)
    add_matching_args(ap)
    add_graph_args(ap)
    add_flow_args(ap, with_visualize=False)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--assignments", nargs="+", default=None,
                    help="只比较 Sinkhorn 内部的不同分配方式（greedy/hungarian/mutual/one_to_many）")
    ap.add_argument("--thetas", nargs="+", type=float,
                    default=[0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8])
    ap.add_argument("--output", required=True, help="输出 CSV 路径")
    args = ap.parse_args()

    cand = candidate_config_from_args(args)
    match = match_config_from_args(args)
    graph = graph_config_from_args(args)

    pipeline = GraphCDPipeline(
        sam3_checkpoint=args.sam3_ckpt, prompts=args.prompts,
        match_cfg=match, candidate_cfg=cand, graph_cfg=graph,
        device=args.device, resolution=args.resolution,
        window_size=args.window_size, window_stride=args.window_stride,
        merge_iou=args.merge_iou, merge_containment=args.merge_containment,
        merge_prompts=args.merge_prompts,
        confidence_threshold=args.confidence_threshold, feature_key=args.feature_key,
        flow=args.binary_keyword_flow, cache_dir=args.cache_dir,
    )
    ds = build_dataset(args, return_binary=True, return_semantic=False)
    pairs = []
    for idx in range(len(ds)):
        name = ds.get_mask_name(idx)
        sample = ds[idx]
        img_a, img_b, gt = sample[0], sample[1], sample[2]
        na, nb = pipeline.get_raw_nodes(img_a, img_b, name)
        pairs.append({"name": name, "shape": img_a.shape[:2],
                      "na": na, "nb": nb, "gt": __import__("numpy").asarray(gt).astype(bool)})

    # 候选优化只做一次，四组配置共用
    prepared = prepare_all(pairs, pipeline, cand)
    print(f"[数据] {args.mode}  {len(pairs)} 对  θ∈{args.thetas}")

    rows = []
    if args.assignments:
        combos = [(f"sinkhorn[{a}]", {"matching": "sinkhorn", "assignment": a})
                  for a in args.assignments]
    else:
        combos = [(meth, {"matching": meth}) for meth in args.methods]
    for method, kw in combos:
        for theta in args.thetas:
            m = replace(match, match_threshold=float(theta), **kw)
            met = evaluate(pairs, pipeline, cand, m, graph, prepared)
            rows.append({"dataset": os.path.basename(os.path.normpath(args.cache_dir)) if args.cache_dir else args.mode,
                         "method": method, "theta": theta,
                         "IoU": met["IoU"], "F1": met["F1"],
                         "Precision": met["Precision"], "Recall": met["Recall"]})
        best = max((r for r in rows if r["method"] == method), key=lambda r: r["IoU"])
        print(f"  {method:18s} 最佳 θ={best['theta']:.2f}  "
              f"IoU={best['IoU']:.4f}  F1={best['F1']:.4f}")
        for r in rows[-len(args.thetas):]:
            print(f"      θ={r['theta']:.2f}  IoU={r['IoU']:.4f}  F1={r['F1']:.4f}  "
                  f"P={r['Precision']:.4f}  R={r['Recall']:.4f}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[写入] {args.output}")


if __name__ == "__main__":
    main()
