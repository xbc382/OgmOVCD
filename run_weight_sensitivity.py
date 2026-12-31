from __future__ import annotations
import argparse
import csv
import os
from dataclasses import replace
from typing import Dict, List, Tuple
import numpy as np
import plot_utils as pu
from core import MatchConfig, change_map_from_result, combine_similarity, match_probability, result_from_probability, shape_reliability, similarity_components, valid_pairs
from graph_check import build_adjacency, graph_structure_check
from pipeline import relax_similarity_floor
from run_graph_cd import add_candidate_args, add_data_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args, build_dataset, build_pipeline, graph_config_from_args, match_config_from_args
from utils_eval import Evaluator, binary_metrics

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='三要素权重 α/β/γ 的单纯形网格敏感性分析（默认验证集）', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p, with_visualize=False)
    g = p.add_argument_group('扫描设置')
    g.add_argument('--step', type=float, default=0.1, help='单纯形网格步长（需整除 1）')
    p.set_defaults(mode='val', output_dir='./result/weight_sensitivity', eval=True)
    return p.parse_args(argv)

def _r(x: float) -> float:
    return round(float(x), 6)

def _weights_of(cfg: MatchConfig) -> np.ndarray:
    w = np.array([cfg.feature_weight, cfg.position_weight, cfg.overlap_weight], dtype=float)
    return w / w.sum()

def with_weights(base: MatchConfig, w) -> MatchConfig:
    return replace(base, feature_weight=_r(w[0]), position_weight=_r(w[1]), overlap_weight=_r(w[2]))

def eval_key(cfg: MatchConfig) -> Tuple:
    d = _r(cfg.effective_dynamic_delta)
    return (_r(cfg.feature_weight), _r(cfg.position_weight), _r(cfg.overlap_weight), d, _r(cfg.dynamic_area_scale) if d > 0 else None, _r(cfg.dynamic_aspect_scale) if d > 0 else None)

def simplex_settings(base: MatchConfig, step: float) -> List[Dict]:
    n = int(round(1.0 / step))
    if n < 1 or abs(n * step - 1.0) > 1e-06:
        raise ValueError(f'--step 必须整除 1（如 0.1、0.125、0.05），收到 {step}')
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            w = (i / n, j / n, max(1.0 - i / n - j / n, 0.0))
            out.append({'point': tuple((_r(x) for x in w)), 'lattice': True, 'cfg': with_weights(base, w)})
    w0 = tuple((_r(x) for x in _weights_of(base)))
    if all((s['point'] != w0 for s in out)):
        out.append({'point': w0, 'lattice': False, 'cfg': with_weights(base, w0)})
    return out

def evaluate_pair(prepared, cfg: MatchConfig, graph_cfg, shape) -> np.ndarray:
    probs = []
    for grp in prepared:
        comps = grp['comps']
        if cfg.effective_dynamic_delta > 0:
            kk = (cfg.dynamic_area_scale, cfg.dynamic_aspect_scale)
            if kk not in grp['shape_t']:
                t_a, t_b = shape_reliability(grp['na'], grp['nb'], cfg)
                grp['shape_t'][kk] = 0.5 * (t_a[:, None] + t_b[None, :])
            comps = {**comps, 'shape_t': grp['shape_t'][kk]}
        S = combine_similarity(comps, cfg)
        P, _, _ = match_probability(S, grp['valid'], cfg)
        probs.append((S, P))
    change = np.zeros(shape, dtype=np.uint8)
    for grp, (S, P) in zip(prepared, probs):
        res = result_from_probability(S, P, grp['valid'], cfg, {'valid': grp['valid']})
        if graph_cfg.enabled_steps:
            res, _ = graph_structure_check(grp['na'], grp['nb'], res, shape, graph_cfg, match_threshold=cfg.match_threshold, similarity_floor=relax_similarity_floor(cfg), adj_a=grp['adj_a'], adj_b=grp['adj_b'])
        change |= change_map_from_result(grp['na'], grp['nb'], res, shape)
    return change

def _metric(metrics: Dict, key: str) -> float:
    v = metrics.get(key)
    return float('nan') if v is None else float(v)

def write_csv(path: str, settings: List[Dict], theta: float, results: Dict) -> None:
    fields = ['alpha', 'beta', 'gamma', 'match_threshold', 'IoU']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in settings:
            cfg = s['cfg']
            m = results[s['key']]
            w.writerow({'alpha': cfg.feature_weight, 'beta': cfg.position_weight, 'gamma': cfg.overlap_weight, 'match_threshold': theta, 'IoU': f"{m['IoU']:.4f}"})

def plot_simplex(out_dir, settings, results, theta0, step, base_point) -> None:
    lattice = [s for s in settings if s.get('lattice')]
    points = [s['point'] for s in lattice]
    vals = [_metric(results[s['key']], 'IoU') for s in lattice]
    all_vals = [(_metric(results[s['key']], 'IoU'), s) for s in settings]
    best_v, best_s = max(all_vals, key=lambda t: np.nan_to_num(t[0], nan=-1.0))
    default_v = [v for v, s in all_vals if s['point'] == base_point]
    marks = [{'point': base_point, 'marker': 'o', 'label': f'default {base_point}: {default_v[0] * 100:.1f}' if default_v else 'default'}, {'point': best_s['point'], 'marker': '*', 'label': f"best {best_s['point']}: {best_v * 100:.1f}"}]
    pu.ternary_heatmap(os.path.join(out_dir, 'ternary_iou.png'), points, vals, step, 'IoU (%)', title=f'IoU over α + β + γ = 1 (θ = {theta0:g})', marks=marks)

def main(argv=None) -> None:
    args = parse_args(argv)
    if args.task_mode != 'binary':
        raise ValueError('敏感性分析只支持二值任务（--task-mode binary）')
    os.makedirs(args.output_dir, exist_ok=True)
    base_cfg = match_config_from_args(args)
    graph_cfg = graph_config_from_args(args)
    theta0 = base_cfg.match_threshold
    base_point = tuple((_r(x) for x in _weights_of(base_cfg)))
    settings = simplex_settings(base_cfg, args.step)
    unique: Dict[Tuple, MatchConfig] = {}
    for s in settings:
        s['key'] = eval_key(s['cfg'])
        unique.setdefault(s['key'], s['cfg'])
    dataset = build_dataset(args, return_binary=True, return_semantic=False)
    pipeline = build_pipeline(args)
    evaluators = {k: Evaluator(num_class=2) for k in unique}
    print(f'[开始] {args.mode} 集 {len(dataset)} 对 | simplex 步长 {args.step:g} | {len(settings)} 组设置（去重后 {len(unique)} 组）', flush=True)
    print(f'  基准匹配参数 {base_cfg.to_dict()}', flush=True)
    static_cfg = replace(base_cfg, dynamic_weights=False)
    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        img_a, img_b, gt = dataset[idx]
        shape = img_a.shape[:2]
        nodes_a_raw, nodes_b_raw = pipeline.get_raw_nodes(img_a, img_b, name=name)
        groups, _ = pipeline.prepare(nodes_a_raw, nodes_b_raw, shape)
        prepared = []
        for _, na, nb in groups:
            prepared.append({'na': na, 'nb': nb, 'comps': similarity_components(na, nb, shape, static_cfg), 'shape_t': {}, 'valid': valid_pairs(na, nb, base_cfg), 'adj_a': build_adjacency(na, graph_cfg) if graph_cfg.enabled_steps else None, 'adj_b': build_adjacency(nb, graph_cfg) if graph_cfg.enabled_steps else None})
        gt_i = gt.astype(int)
        for key, cfg in unique.items():
            change = evaluate_pair(prepared, cfg, graph_cfg, shape)
            evaluators[key].add_batch(gt_i, change.astype(int))
        if (idx + 1) % 10 == 0 or idx + 1 == len(dataset):
            print(f'  进度 {idx + 1}/{len(dataset)}', flush=True)
    results = {k: binary_metrics(ev) for k, ev in evaluators.items()}
    write_csv(os.path.join(args.output_dir, 'weight_sensitivity.csv'), settings, theta0, results)
    plot_simplex(args.output_dir, settings, results, theta0, args.step, base_point)
    print(f'[完成] 结果写入 {args.output_dir}', flush=True)
if __name__ == '__main__':
    main()
