"""
run_conf_sensitivity.py —— SAM 3 置信度阈值敏感性分析

置信度阈值决定候选掩码的取舍，改变它必须重跑 SAM 3 推理，无法复用其他阈值的缓存，
因此单独成脚本：对每个阈值建一份缓存，再用同一套下游配置（滑窗合并后的全部模块、
带虚拟节点的 Sinkhorn）评估精度。

用法：
  python run_conf_sensitivity.py --data-root /root/autodl-tmp/LEVIR-CD --mode test \\
      --prompts building buildings house --sam3-ckpt ./sam3/model/sam3.pt \\
      --window-size 512 --window-stride 384 \\
      --confidences 0.10 0.15 0.20 0.25 0.30 0.40 \\
      --cache-root ./cache_conf_LEVIR --output result/conf_LEVIR_test.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import os

import numpy as np

from pipeline import GraphCDPipeline
from run_graph_cd import (
    add_candidate_args, add_data_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args,
    build_dataset, candidate_config_from_args, graph_config_from_args, match_config_from_args,
)
from run_param_sweep import _metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    add_sam3_args(ap)
    add_candidate_args(ap)
    add_matching_args(ap)
    add_graph_args(ap)
    add_flow_args(ap, with_visualize=False)
    ap.add_argument("--confidences", nargs="+", type=float,
                    default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.40])
    ap.add_argument("--cache-root", required=True, help="各置信度缓存的父目录")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cand = candidate_config_from_args(args)
    match = match_config_from_args(args)
    graph = graph_config_from_args(args)

    ds = build_dataset(args, return_binary=True, return_semantic=False)
    print(f"[置信度扫描] {len(ds)} 对影像，阈值 {args.confidences}", flush=True)

    rows = []
    for conf in args.confidences:
        cache_dir = os.path.join(args.cache_root, f"c{conf:.2f}")
        pipeline = GraphCDPipeline(
            sam3_checkpoint=args.sam3_ckpt, prompts=args.prompts,
            match_cfg=match, candidate_cfg=cand, graph_cfg=graph,
            device=args.device, resolution=args.resolution,
            confidence_threshold=conf, feature_key=args.feature_key,
            flow=args.binary_keyword_flow, cache_dir=cache_dir,
            window_size=args.window_size, window_stride=args.window_stride,
            merge_iou=args.merge_iou, merge_containment=args.merge_containment,
            merge_prompts=args.merge_prompts,
        )
        # 逐对流式评估：每对影像算完即释放掩码，内存不随数据集规模增长
        # （一次性保留全部节点时，SECOND 1694 对 × 约 80 候选会超出容器 80 GB 内存上限）
        raw = tp = fp = fn = 0
        for idx in range(len(ds)):
            name = ds.get_mask_name(idx)
            s = ds[idx]
            img_a, img_b = s[0], s[1]
            gt = np.asarray(s[2]).astype(bool)
            na, nb = pipeline.get_raw_nodes(img_a, img_b, name)
            raw += len(na) + len(nb)
            groups, cinfo = pipeline.prepare(na, nb, img_a.shape[:2], cand)
            out = pipeline.match_prepared(groups, img_a.shape[:2], match, graph, cinfo.stats)
            pred = out.change_map.astype(bool)
            tp += int(np.count_nonzero(pred & gt))
            fp += int(np.count_nonzero(pred & ~gt))
            fn += int(np.count_nonzero(~pred & gt))
            del na, nb, groups, cinfo, out, pred
        m = _metrics(tp, fp, fn)
        n = len(ds)
        rows.append({"confidence": conf, "raw_candidates": raw, "raw_per_pair": raw / max(1, n), **m})
        print(f"[conf={conf:.2f}] IoU={m['IoU']:.4f} F1={m['F1']:.4f} "
              f"P={m['Precision']:.4f} R={m['Recall']:.4f}  候选/对={raw / max(1, n):.1f}", flush=True)
        del pipeline
        gc.collect()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[写入] {args.output}", flush=True)


if __name__ == "__main__":
    main()
