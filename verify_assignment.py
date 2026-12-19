"""
verify_assignment.py —— 核查贪心 / 匈牙利 / 互为最优三种分配为什么会得到完全相同的结果

对每对影像计算相似度 S 与 Sinkhorn 概率 P，然后：
  ① 在 P 上分别用 greedy / hungarian / mutual 分配，比较匹配对集合；
  ② 在 S 上分别用 greedy / hungarian（--matching 两条路径）比较；
  ③ 统计每行 / 每列中 P ≥ θ 的元素个数，以及 P 的行和上限。

预期解释：带虚拟节点的 Sinkhorn 输出 P 满足每行（每列）真实部分之和 ≤ 1。
当 θ ≥ 0.5 时，一行里不可能同时有两个元素 ≥ θ（否则行和 > 1），
因此可行边集里每行、每列至多一条边，贪心解唯一，必然等于匈牙利最优解。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from core import (
    assign, assign_direct, match_probability, similarity_components, valid_pairs, combine_similarity,
)
from graph_check import GraphCheckConfig  # noqa: F401  (保持与主流程一致的导入路径)
from pipeline import GraphCDPipeline
from run_graph_cd import (
    add_candidate_args, add_data_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args,
    build_dataset, candidate_config_from_args, graph_config_from_args, match_config_from_args,
)


def pair_sets(pairs) -> set:
    return set((int(i), int(j)) for i, j in pairs)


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
    theta = float(args.match_threshold)

    pipeline = GraphCDPipeline(
        sam3_checkpoint=args.sam3_ckpt, prompts=args.prompts,
        match_cfg=mcfg, candidate_cfg=candidate_config_from_args(args),
        graph_cfg=graph_config_from_args(args), device=args.device,
        resolution=args.resolution, confidence_threshold=args.confidence_threshold,
        window_size=args.window_size, window_stride=args.window_stride,
        merge_iou=args.merge_iou, merge_containment=args.merge_containment,
        merge_prompts=args.merge_prompts,
        feature_key=args.feature_key, flow=args.binary_keyword_flow, cache_dir=args.cache_dir,
    )
    ds = build_dataset(args, return_binary=True, return_semantic=False)

    stats = {
        "pairs": 0, "nodes": 0, "match_pairs": 0,
        "P_greedy_vs_hungarian_diff": 0, "P_greedy_vs_mutual_diff": 0,
        "S_greedy_vs_hungarian_diff": 0,
        "rows_multi_ge_theta": 0, "cols_multi_ge_theta": 0,  # 一行/列里 ≥θ 的元素 ≥2 的次数
        "max_entries_per_row": 0, "max_entries_per_col": 0,
        "max_row_sum_P": 0.0, "max_col_sum_P": 0.0,
        # S 上“次优与最优很接近”的比例：解释为什么两种分配在 S 上也常常一致
        "rows_best_margin_lt_0.05": 0, "rows_with_two_ge_theta_S": 0,
    }

    for idx in range(len(ds)):
        name = ds.get_mask_name(idx)
        sample = ds[idx]
        img_a, img_b = sample[0], sample[1]
        groups, _ = pipeline.prepare(*pipeline.get_raw_nodes(img_a, img_b, name),
                                     img_a.shape[:2], candidate_config_from_args(args))
        for _, na, nb in groups:
            if not na or not nb:
                continue
            shape = img_a.shape[:2]
            comps = similarity_components(na, nb, shape, mcfg)
            S = combine_similarity(comps, mcfg)
            valid = valid_pairs(na, nb, mcfg)
            P, _, _ = match_probability(S, valid, sink)

            stats["pairs"] += 1
            stats["nodes"] += len(na) + len(nb)

            g = pair_sets(assign(P, valid, theta, "greedy")[0])
            h = pair_sets(assign(P, valid, theta, "hungarian")[0])
            mu = pair_sets(assign(P, valid, theta, "mutual")[0])
            gs = pair_sets(assign(S, valid, theta, "greedy")[0])
            hs = pair_sets(assign(S, valid, theta, "hungarian")[0])
            stats["match_pairs"] += len(g)
            stats["P_greedy_vs_hungarian_diff"] += int(g != h)
            stats["P_greedy_vs_mutual_diff"] += int(g != mu)
            stats["S_greedy_vs_hungarian_diff"] += int(gs != hs)

            ok = valid & (P >= theta)
            ent_row = ok.sum(axis=1)
            ent_col = ok.sum(axis=0)
            stats["rows_multi_ge_theta"] += int((ent_row >= 2).sum())
            stats["cols_multi_ge_theta"] += int((ent_col >= 2).sum())
            stats["max_entries_per_row"] = max(stats["max_entries_per_row"], int(ent_row.max()))
            stats["max_entries_per_col"] = max(stats["max_entries_per_col"], int(ent_col.max()))
            stats["max_row_sum_P"] = max(stats["max_row_sum_P"], float(P.sum(axis=1).max()))
            stats["max_col_sum_P"] = max(stats["max_col_sum_P"], float(P.sum(axis=0).max()))

            okS = valid & (S >= theta)
            stats["rows_with_two_ge_theta_S"] += int((okS.sum(axis=1) >= 2).sum())
            Sm = np.where(valid, S, -np.inf)
            if Sm.shape[1] >= 2:
                top2 = np.sort(Sm, axis=1)[:, -2:]
                margin = top2[:, 1] - top2[:, 0]
                stats["rows_best_margin_lt_0.05"] += int((margin < 0.05).sum())

    print(f"[数据集] {args.mode}  影像对 {stats['pairs']}  节点 {stats['nodes']}  匹配对 {stats['match_pairs']}")
    print(f"[θ] {theta}    [z] {mcfg.dustbin_score}")
    print()
    print("① Sinkhorn 概率 P 上的三种分配：")
    print(f"   greedy ≠ hungarian 的影像对: {stats['P_greedy_vs_hungarian_diff']}")
    print(f"   greedy ≠ mutual    的影像对: {stats['P_greedy_vs_mutual_diff']}")
    print(f"   每行 P≥θ 元素数的最大值: {stats['max_entries_per_row']}（出现 ≥2 个的行数 {stats['rows_multi_ge_theta']}）")
    print(f"   每列 P≥θ 元素数的最大值: {stats['max_entries_per_col']}（出现 ≥2 个的列数 {stats['cols_multi_ge_theta']}）")
    print(f"   P 的行和最大值 {stats['max_row_sum_P']:.6f}，列和最大值 {stats['max_col_sum_P']:.6f}")
    print()
    print("② 直接在 S 上分配（--matching greedy / hungarian）：")
    print(f"   greedy ≠ hungarian 的影像对: {stats['S_greedy_vs_hungarian_diff']}")
    print(f"   一行中 S≥θ 的元素 ≥2 的行数: {stats['rows_with_two_ge_theta_S']}")
    print(f"   最优与次优差 < 0.05 的行数: {stats['rows_best_margin_lt_0.05']}")


if __name__ == "__main__":
    main()
