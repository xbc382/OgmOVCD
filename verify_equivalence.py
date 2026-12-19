"""
verify_equivalence.py —— 逐 θ 严格核查三种分配得到的匹配对是否完全相同

对每对影像、每个 θ，比较：
  S 上 greedy vs hungarian
  S 上 hungarian vs hungarian_dustbin（带虚拟节点）
  P 上 greedy vs hungarian

并统计“贪心可能输给匈牙利”的唯一情形：同一行/列里有两个以上可行边。
另外记录两种解的总权重差 Σ S，判断是否存在真正的冲突。

用法：
  python verify_equivalence.py --data-root /root/autodl-tmp/LEVIR-CD --mode test \\
      --prompts building --sam3-ckpt ./sam3/model/sam3.pt \\
      --cache-dir ./cache/LEVIR-CD_test
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from core import (
    assign, assign_hungarian_dustbin, combine_similarity, match_probability,
    similarity_components, valid_pairs,
)
from pipeline import GraphCDPipeline
from run_graph_cd import (
    add_candidate_args, add_data_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args,
    build_dataset, candidate_config_from_args, graph_config_from_args, match_config_from_args,
)

THETAS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)


def as_set(pairs):
    return set((int(i), int(j)) for i, j in pairs)


def weight(S, pairs):
    return float(sum(S[i, j] for i, j in pairs))


def main() -> None:
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    add_sam3_args(ap)
    add_candidate_args(ap)
    add_matching_args(ap)
    add_graph_args(ap)
    add_flow_args(ap, with_visualize=False)
    args = ap.parse_args()

    mcfg = match_config_from_args(args)
    sink = replace(mcfg, matching="sinkhorn")
    z = float(args.dustbin_score)
    cand = candidate_config_from_args(args)
    graph = graph_config_from_args(args)

    pipeline = GraphCDPipeline(
        sam3_checkpoint=args.sam3_ckpt, prompts=args.prompts, match_cfg=mcfg,
        candidate_cfg=cand, graph_cfg=graph, device=args.device,
        resolution=args.resolution, confidence_threshold=args.confidence_threshold,
        window_size=args.window_size, window_stride=args.window_stride,
        merge_iou=args.merge_iou, merge_containment=args.merge_containment,
        merge_prompts=args.merge_prompts,
        feature_key=args.feature_key, flow=args.binary_keyword_flow, cache_dir=args.cache_dir,
    )
    ds = build_dataset(args, return_binary=True, return_semantic=False)

    acc = {t: {"S_g_h": 0, "S_h_hd": 0, "P_g_h": 0, "rows2": 0, "cols2": 0,
               "pairs": 0, "gap": 0.0} for t in THETAS}

    for idx in range(len(ds)):
        name = ds.get_mask_name(idx)
        sample = ds[idx]
        img_a, img_b = sample[0], sample[1]
        groups, _ = pipeline.prepare(*pipeline.get_raw_nodes(img_a, img_b, name),
                                     img_a.shape[:2], cand)
        for _, na, nb in groups:
            if not na or not nb:
                continue
            shape = img_a.shape[:2]
            comps = similarity_components(na, nb, shape, mcfg)
            S = combine_similarity(comps, mcfg)
            valid = valid_pairs(na, nb, mcfg)
            P, _, _ = match_probability(S, valid, sink)
            for t in THETAS:
                g = as_set(assign(S, valid, t, "greedy")[0])
                h = as_set(assign(S, valid, t, "hungarian")[0])
                hd = as_set(assign_hungarian_dustbin(S, valid, t, z)[0])
                pg = as_set(assign(P, valid, t, "greedy")[0])
                ph = as_set(assign(P, valid, t, "hungarian")[0])
                a = acc[t]
                a["pairs"] += len(g)
                a["S_g_h"] += int(g != h)
                a["S_h_hd"] += int(h != hd)
                a["P_g_h"] += int(pg != ph)
                if g != h:
                    a["gap"] += weight(S, h) - weight(S, g)
                okS = valid & (S >= t)
                a["rows2"] += int((okS.sum(axis=1) >= 2).sum())
                a["cols2"] += int((okS.sum(axis=0) >= 2).sum())

    print(f"[数据] {args.mode}   虚拟节点得分 z={z}")
    print(f"{'θ':>5} {'匹配对':>7} {'S:g≠h':>7} {'S:h≠hd':>8} {'P:g≠h':>7} "
          f"{'行冲突':>7} {'列冲突':>7} {'权重差':>8}")
    for t in THETAS:
        a = acc[t]
        print(f"{t:>5.2f} {a['pairs']:>7} {a['S_g_h']:>7} {a['S_h_hd']:>8} "
              f"{a['P_g_h']:>7} {a['rows2']:>7} {a['cols2']:>7} {a['gap']:>8.4f}")
    print("\nS 上会改变结果的前提：行/列冲突数 > 0（否则可行边已是一组互不冲突的匹配，贪心即最优）")


if __name__ == "__main__":
    main()
