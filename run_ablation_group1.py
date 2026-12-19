"""
run_ablation_group1.py —— 参数敏感性分析（论文图4）：温度 τ × 匹配阈值 θ（× 虚拟节点得分 z）

审稿意见 14：超参数不能在测试集上选取。因此本脚本默认 --mode val：
在验证集上扫描参数，选出最优组合后，固定用于所有测试集（run_graph_cd.py --mode test）。

设计要点
  1. 候选节点（SAM 3 推理，最耗时）每对影像只算一次，并缓存到 --cache-dir
     （未指定时为 <output-dir>/node_cache）；重跑或换参数直接复用。
  2. 候选掩码优化（去重 + DBSCAN）与对象图邻接关系只与节点有关，每对影像只算一次；
  3. 相似度矩阵 S 与 τ、z、θ 无关，每组也只算一次；每个 (z, τ) 只做一次 Sinkhorn，各 θ 复用同一个 P。
  4. 图结构一致性校验使用主流程的同一实现（graph_check.py），因此扫描得到的指标与正式实验一致。
  5. 输出（<output-dir>/）：
       sensitivity_results.csv           全部 (z, τ, θ) 的 IoU / F1 / Precision / Recall
       iou_vs_threshold[_z*].png         x=θ, y=IoU, 每个 τ 一条折线（论文图4样式）
       f1_grid[_z*].png / .csv           行=τ, 列=θ 的 F1 网格
       best_params.json                  按 --select-metric 选出的最优组合与对应命令行参数
       run_config.json                   本次扫描的完整参数

参数修改方式
  - 扫描网格：--temperatures / --thresholds / --dustbin-scores（空格分隔的数列）
  - 选优指标：--select-metric iou | f1
  - 其余参数（权重、改进重叠度、分配方式、候选掩码优化、图结构一致性校验、SAM 3、提示词等）
    与 run_graph_cd.py 同名同义（说明见该文件头部），扫描过程中保持固定。

示例（LEVIR-CD 验证集）
  python run_ablation_group1.py --data-root /root/autodl-tmp/LEVIR-CD --mode val --prompts building \\
      --sam3-ckpt /root/autodl-tmp/sam3_graph/sam3/model/sam3.pt --output-dir ./result/sensitivity_LEVIR_val
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import replace

import matplotlib
import numpy as np

matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt

from core import change_map_from_result, compute_similarity, match_probability, result_from_probability, valid_pairs
from graph_check import build_adjacency, graph_structure_check
from pipeline import relax_similarity_floor
from run_graph_cd import (
    add_candidate_args,
    add_data_args,
    add_flow_args,
    add_graph_args,
    add_matching_args,
    add_sam3_args,
    build_dataset,
    build_pipeline,
    graph_config_from_args,
    match_config_from_args,
    save_run_config,
)
from utils_eval import Evaluator, binary_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="参数敏感性分析：τ × θ（× z），默认在验证集上进行",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p, with_visualize=False)
    g = p.add_argument_group("扫描网格")
    g.add_argument("--temperatures", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2])
    g.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    g.add_argument("--dustbin-scores", type=float, nargs="+", default=[0.4, 0.45, 0.5, 0.55, 0.6])
    g.add_argument("--select-metric", choices=["iou", "f1"], default="iou")
    p.set_defaults(mode="val", output_dir="./result/sensitivity", eval=True)
    return p.parse_args()


def plot_lines(thresholds, temperatures, matrix, ylabel: str, title: str, out_path: str) -> None:
    plt.figure(figsize=(7.5, 5.0))
    cmap = plt.get_cmap("viridis")
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for i, t in enumerate(temperatures):
        plt.plot(
            thresholds,
            matrix[i],
            marker=markers[i % len(markers)],
            markersize=6,
            linewidth=2.0,
            color=cmap(i / max(len(temperatures) - 1, 1)),
            label=f"τ = {t:g}",
        )
    margin = (max(thresholds) - min(thresholds)) * 0.08
    plt.xlim(min(thresholds) - margin, max(thresholds) + margin)
    plt.xticks(thresholds, [f"{v:g}" for v in thresholds])
    plt.xlabel("Match threshold θ", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=13)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(title="Sinkhorn temperature", fontsize=10, title_fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_grid(thresholds, temperatures, mat, label: str, out_png: str, out_csv: str) -> None:
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["temperature\\threshold"] + [f"{v:g}" for v in thresholds])
        for i, t in enumerate(temperatures):
            w.writerow([f"{t:g}"] + [f"{mat[i, j]:.4f}" for j in range(len(thresholds))])
    fig, ax = plt.subplots(figsize=(1.4 * len(thresholds) + 1.5, 0.8 * len(temperatures) + 1.5))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(thresholds)))
    ax.set_yticks(np.arange(len(temperatures)))
    ax.set_xticklabels([f"{v:g}" for v in thresholds])
    ax.set_yticklabels([f"{t:g}" for t in temperatures])
    ax.set_xlabel("Match threshold θ", fontsize=12)
    ax.set_ylabel("Sinkhorn temperature τ", fontsize=12)
    if not np.isfinite(mat).any():  # 该参数组合下没有预测出任何变化像素，F1 全为 nan
        mat = np.nan_to_num(mat, nan=0.0)
    bi, bj = np.unravel_index(np.nanargmax(mat), mat.shape)
    vmax = np.nanmax(mat)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center", fontsize=9,
                    color="white" if mat[i, j] < 0.5 * vmax else "black",
                    fontweight="bold" if (i, j) == (bi, bj) else "normal")
    ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2.5))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()
    if args.task_mode != "binary":
        raise ValueError("敏感性分析只支持二值任务（--task-mode binary）")
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.cache_dir:
        args.cache_dir = os.path.join(args.output_dir, "node_cache")

    base_cfg = match_config_from_args(args)
    graph_cfg = graph_config_from_args(args)
    is_sinkhorn = base_cfg.matching == "sinkhorn"
    taus = args.temperatures if is_sinkhorn else [base_cfg.temperature]
    zs = args.dustbin_scores if (is_sinkhorn and base_cfg.use_dustbin) else [base_cfg.dustbin_score]
    if not is_sinkhorn:
        print(f"[提示] --matching {base_cfg.matching} 不经过 Sinkhorn，τ 与 z 不生效；只扫描 θ")
    thrs = args.thresholds
    dataset = build_dataset(args, return_binary=True, return_semantic=False)
    pipeline = build_pipeline(args)
    evaluators = {
        (zi, ti, hi): Evaluator(num_class=2)
        for zi in range(len(zs)) for ti in range(len(taus)) for hi in range(len(thrs))
    }
    print(f"[开始] {args.mode} 集 {len(dataset)} 对 | z={zs} τ={taus} θ={thrs}")
    print(f"  候选优化 {pipeline.candidate_cfg.to_dict()}\n  结构校验 {graph_cfg.to_dict()}")

    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        img_a, img_b, gt = dataset[idx]
        shape = img_a.shape[:2]
        nodes_a_raw, nodes_b_raw = pipeline.get_raw_nodes(img_a, img_b, name=name)
        # 候选掩码优化 + 对象图邻接：只与节点有关，每对影像只做一次
        groups_raw, _ = pipeline.prepare(nodes_a_raw, nodes_b_raw, shape)
        prepared = []
        for _, na, nb in groups_raw:
            S, _ = compute_similarity(na, nb, shape, base_cfg) if (na and nb) else (np.zeros((len(na), len(nb))), None)
            valid = valid_pairs(na, nb, base_cfg)
            adj_a = build_adjacency(na, graph_cfg) if graph_cfg.enabled_steps else None
            adj_b = build_adjacency(nb, graph_cfg) if graph_cfg.enabled_steps else None
            prepared.append((na, nb, S, valid, adj_a, adj_b))

        for zi, z in enumerate(zs):
            for ti, tau in enumerate(taus):
                cfg = replace(base_cfg, temperature=tau, dustbin_score=z)
                probs = [match_probability(S, valid, cfg)[0] for _, _, S, valid, _, _ in prepared]
                for hi, thr in enumerate(thrs):
                    cfg_h = replace(cfg, match_threshold=thr)
                    change = np.zeros(shape, dtype=np.uint8)
                    for (na, nb, S, valid, adj_a, adj_b), P in zip(prepared, probs):
                        res = result_from_probability(S, P, valid, cfg_h, {"valid": valid})
                        if graph_cfg.enabled_steps:
                            res, _ = graph_structure_check(
                                na, nb, res, shape, graph_cfg,
                                match_threshold=thr, similarity_floor=relax_similarity_floor(cfg_h),
                                adj_a=adj_a, adj_b=adj_b,
                            )
                        change |= change_map_from_result(na, nb, res, shape)
                    evaluators[(zi, ti, hi)].add_batch(gt.astype(int), change.astype(int))
        if (idx + 1) % 20 == 0 or idx + 1 == len(dataset):
            print(f"  进度 {idx + 1}/{len(dataset)}")

    rows = []
    for (zi, ti, hi), ev in evaluators.items():
        rows.append({"dustbin_score": zs[zi], "temperature": taus[ti], "match_threshold": thrs[hi], **binary_metrics(ev)})
    with open(os.path.join(args.output_dir, "sensitivity_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    key = "IoU" if args.select_metric == "iou" else "F1"
    for zi, z in enumerate(zs):
        suffix = f"_z{z:g}" if len(zs) > 1 else ""
        iou_mat = np.array([[binary_metrics(evaluators[(zi, ti, hi)])["IoU"] for hi in range(len(thrs))] for ti in range(len(taus))])
        f1_mat = np.array([[binary_metrics(evaluators[(zi, ti, hi)])["F1"] for hi in range(len(thrs))] for ti in range(len(taus))])
        title = f"{args.mode} set" + (f", dustbin z = {z:g}" if len(zs) > 1 else "")
        plot_lines(thrs, taus, iou_mat, "IoU", title, os.path.join(args.output_dir, f"iou_vs_threshold{suffix}.png"))
        plot_grid(thrs, taus, f1_mat, "F1", os.path.join(args.output_dir, f"f1_grid{suffix}.png"),
                  os.path.join(args.output_dir, f"f1_grid{suffix}.csv"))

    best = max(rows, key=lambda r: float(np.nan_to_num(r[key], nan=-1.0)))
    best_record = {
        "selected_on": f"{args.data_root} [{args.mode}]",
        "select_metric": key,
        "best": best,
        "command_args": f"--temperature {best['temperature']:g} --dustbin-score {best['dustbin_score']:g} "
                        f"--match-threshold {best['match_threshold']:g}",
    }
    with open(os.path.join(args.output_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_record, f, ensure_ascii=False, indent=2)
    save_run_config(args, args.output_dir, {"best": best_record})
    print(f"[最优] {key}={best[key]:.4f} @ {best_record['command_args']}")
    print("       请把上述参数固定后用 run_graph_cd.py 在测试集上运行。")


if __name__ == "__main__":
    main()
