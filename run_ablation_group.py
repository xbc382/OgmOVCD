from __future__ import annotations
import argparse
import csv
import os
from dataclasses import replace
import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import change_map_from_result, compute_similarity, match_probability, result_from_probability, valid_pairs
from graph_check import build_adjacency, graph_structure_check
from pipeline import relax_similarity_floor
from run_graph_cd import add_candidate_args, add_data_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args, build_dataset, build_pipeline, graph_config_from_args, match_config_from_args
from utils_eval import Evaluator, binary_metrics

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='温度 τ × 匹配阈值 θ 敏感性分析（默认验证集）', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p, with_visualize=False)
    g = p.add_argument_group('扫描网格')
    g.add_argument('--temperatures', type=float, nargs='+', default=[0.01, 0.02, 0.05, 0.1, 0.2])
    g.add_argument('--thresholds', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    p.set_defaults(mode='val', output_dir='./result/sensitivity', eval=True)
    return p.parse_args()

def plot_lines(thresholds, temperatures, matrix, out_path: str) -> None:
    plt.figure(figsize=(7.5, 5.0))
    cmap = plt.get_cmap('viridis')
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    for i, t in enumerate(temperatures):
        plt.plot(thresholds, matrix[i], marker=markers[i % len(markers)], markersize=6, linewidth=2.0, color=cmap(i / max(len(temperatures) - 1, 1)), label=f'τ = {t:g}')
    margin = (max(thresholds) - min(thresholds)) * 0.08
    plt.xlim(min(thresholds) - margin, max(thresholds) + margin)
    plt.xticks(thresholds, [f'{v:g}' for v in thresholds])
    plt.xlabel('Match threshold θ', fontsize=12)
    plt.ylabel('IoU', fontsize=12)
    plt.title('IoU vs match threshold θ', fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(title='Sinkhorn temperature', fontsize=10, title_fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def plot_grid(thresholds, temperatures, mat, out_png: str, out_csv: str) -> None:
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['temperature\\threshold'] + [f'{v:g}' for v in thresholds])
        for i, t in enumerate(temperatures):
            w.writerow([f'{t:g}'] + [f'{mat[i, j]:.4f}' for j in range(len(thresholds))])
    fig, ax = plt.subplots(figsize=(1.4 * len(thresholds) + 1.5, 0.8 * len(temperatures) + 1.5))
    im = ax.imshow(mat, cmap='viridis', aspect='auto')
    ax.set_xticks(np.arange(len(thresholds)))
    ax.set_yticks(np.arange(len(temperatures)))
    ax.set_xticklabels([f'{v:g}' for v in thresholds])
    ax.set_yticklabels([f'{t:g}' for t in temperatures])
    ax.set_xlabel('Match threshold θ', fontsize=12)
    ax.set_ylabel('Sinkhorn temperature τ', fontsize=12)
    if not np.isfinite(mat).any():
        mat = np.nan_to_num(mat, nan=0.0)
    bi, bj = np.unravel_index(np.nanargmax(mat), mat.shape)
    vmax = np.nanmax(mat)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f'{mat[i, j]:.4f}', ha='center', va='center', fontsize=9, color='white' if mat[i, j] < 0.5 * vmax else 'black', fontweight='bold' if (i, j) == (bi, bj) else 'normal')
    ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor='red', linewidth=2.5))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='IoU')
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def main() -> None:
    args = parse_args()
    if args.task_mode != 'binary':
        raise ValueError('敏感性分析只支持二值任务（--task-mode binary）')
    os.makedirs(args.output_dir, exist_ok=True)
    base_cfg = match_config_from_args(args)
    graph_cfg = graph_config_from_args(args)
    is_sinkhorn = base_cfg.matching == 'sinkhorn'
    taus = args.temperatures if is_sinkhorn else [base_cfg.temperature]
    thrs = args.thresholds
    if not is_sinkhorn:
        print(f'[提示] --matching {base_cfg.matching} 不经过 Sinkhorn，τ 不生效；只扫描 θ', flush=True)
    dataset = build_dataset(args, return_binary=True, return_semantic=False)
    pipeline = build_pipeline(args)
    evaluators = {(ti, hi): Evaluator(num_class=2) for ti in range(len(taus)) for hi in range(len(thrs))}
    print(f'[开始] {args.mode} 集 {len(dataset)} 对 | τ={taus} θ={thrs}', flush=True)
    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        img_a, img_b, gt = dataset[idx]
        shape = img_a.shape[:2]
        nodes_a_raw, nodes_b_raw = pipeline.get_raw_nodes(img_a, img_b, name=name)
        groups_raw, _ = pipeline.prepare(nodes_a_raw, nodes_b_raw, shape)
        prepared = []
        for _, na, nb in groups_raw:
            S, _ = compute_similarity(na, nb, shape, base_cfg) if na and nb else (np.zeros((len(na), len(nb))), None)
            valid = valid_pairs(na, nb, base_cfg)
            adj_a = build_adjacency(na, graph_cfg) if graph_cfg.enabled_steps else None
            adj_b = build_adjacency(nb, graph_cfg) if graph_cfg.enabled_steps else None
            prepared.append((na, nb, S, valid, adj_a, adj_b))
        for ti, tau in enumerate(taus):
            cfg = replace(base_cfg, temperature=tau)
            probs = [match_probability(S, valid, cfg)[0] for _, _, S, valid, _, _ in prepared]
            for hi, thr in enumerate(thrs):
                cfg_h = replace(cfg, match_threshold=thr)
                change = np.zeros(shape, dtype=np.uint8)
                for (na, nb, S, valid, adj_a, adj_b), P in zip(prepared, probs):
                    res = result_from_probability(S, P, valid, cfg_h, {'valid': valid})
                    if graph_cfg.enabled_steps:
                        res, _ = graph_structure_check(na, nb, res, shape, graph_cfg, match_threshold=thr, similarity_floor=relax_similarity_floor(cfg_h), adj_a=adj_a, adj_b=adj_b)
                    change |= change_map_from_result(na, nb, res, shape)
                evaluators[ti, hi].add_batch(gt.astype(int), change.astype(int))
        if (idx + 1) % 20 == 0 or idx + 1 == len(dataset):
            print(f'  进度 {idx + 1}/{len(dataset)}', flush=True)
    iou_mat = np.array([[binary_metrics(evaluators[ti, hi])['IoU'] for hi in range(len(thrs))] for ti in range(len(taus))])
    plot_lines(thrs, taus, iou_mat, os.path.join(args.output_dir, 'iou_vs_threshold.png'))
    plot_grid(thrs, taus, iou_mat, os.path.join(args.output_dir, 'iou_grid.png'), os.path.join(args.output_dir, 'iou_grid.csv'))
    print(f'[完成] 结果写入 {args.output_dir}', flush=True)
if __name__ == '__main__':
    main()
