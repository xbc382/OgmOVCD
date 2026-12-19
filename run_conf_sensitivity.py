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
