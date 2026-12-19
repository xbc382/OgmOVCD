"""
run_weight_sensitivity.py —— 三要素权重 α / β / γ 敏感性分析（审稿意见 5、9、14），
以及动态权重参数（Δ、k_A、k_R）的备用扫描。默认在验证集上进行。

═══════════════════════════════════════════════════════════════════════════════
实验方案
═══════════════════════════════════════════════════════════════════════════════
A. 单纯形网格  --sweep simplex（默认开启）
   在 α+β+γ=1 上按步长 --step（0.1）取全部组合，共 66 组，并额外加入默认权重 (0.25, 0.25, 0.5)。
   三个顶点 = 单要素（仅特征 / 仅位置 / 仅重叠），三条边 = 两要素组合，内部 = 三要素组合，
   因此“逐项消融”和“两两交互消融”都包含在这一张图里（审稿意见 9）。
   输出三元热力图（IoU、F1），标出默认权重与最优权重。
B. 单因素扫描  --sweep oat（默认开启）
   以默认权重为中心，令某一权重 w 取 --oat-values，其余两项按默认比例分配 1−w
   （例如 α=0.5 时 β:γ 保持 0.25:0.5，即 β=0.1667、γ=0.3333）。三条曲线画在同一幅图上，
   x = 被扫描权重的取值，y = IoU，空心圆标出默认权重。
C. 动态权重  --sweep dynamic（备用，默认不运行）
   固定 α / β / γ，扫描 Δ × k_A × k_R；Δ = 0 即固定权重。按 k_R 分面，每个 k_A 一条曲线。

θ 的处理：默认 τ、z、θ 全部固定为当前命令行取值（只看权重本身的影响）；
   给出 --thresholds 时，每组权重还会在这些 θ 中取最优，另出一套“重新选 θ 后”的图，
   用于说明“换一组权重后重新选 θ 能否追上默认权重”。
动态权重：A、B 中默认开启（与完整方法一致，--position-weight / --overlap-weight 为基准值，
   实际调整量 δ = min(Δ, β, γ)，β 或 γ 为 0 的组合自动退化为固定权重）；
   加 --no-dynamic-weights 得到固定权重版本。

建议流程（与 run_ablation_group1.py 配合，全部在验证集上）：
   ① run_ablation_group1.py 在默认权重下选 τ / z / θ；
   ② 本脚本以 ① 的参数扫描权重，报告三元图与单因素曲线；若最优区域包含默认权重
      （或与最优相差 < 1 个 IoU 点），说明结果对权重不敏感，沿用默认权重；
      否则改用最优权重，再回到 ① 复核 τ / z / θ；
   ③ 固定全部参数后用 run_graph_cd.py 在测试集上运行一次。

═══════════════════════════════════════════════════════════════════════════════
输出（<output-dir>/）
═══════════════════════════════════════════════════════════════════════════════
  weight_sensitivity.csv      每组设置 × 每个 θ 的 IoU / F1 / Precision / Recall / OA / Kappa
  ternary_iou.png / ternary_f1.png          A（固定 θ）
  ternary_iou_best_theta.png                A（每组权重取最优 θ，仅给出 --thresholds 时）
  oat_iou.png / oat_f1.png                  B（固定 θ）；oat_iou_best_theta.png 同上
  dynamic_iou.png                           C
  weight_summary.json         各扫描的默认值、最优值、与最优相差 1 个 IoU 点以内的组合数
  run_config.json             全部参数

运行开销：SAM 3 推理只在第一次（或缓存不存在时）进行；之后每组设置只做相似度加权、
Sinkhorn、分配与结构校验。LEVIR-CD 验证集 64 对、A+B 共约 100 组设置，预计数分钟到二十分钟。

示例（LEVIR-CD 验证集；τ/z/θ 用 run_ablation_group1.py 选出的值）
  python run_weight_sensitivity.py --data-root /root/autodl-tmp/LEVIR-CD --mode val --prompts building \\
      --sam3-ckpt /root/autodl-tmp/sam3_graph/sam3/model/sam3.pt --cache-dir ./cache/LEVIR-CD_val \\
      --output-dir ./result/weights_LEVIR_val --temperature 0.05 --dustbin-score 0.5 --match-threshold 0.5
  # 同时报告“重新选 θ 后”的结果
  ... --thresholds 0.3 0.4 0.5 0.6
  # 动态权重参数（备用，暂不运行）
  ... --sweep dynamic --output-dir ./result/dynamic_LEVIR_val
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

import plot_utils as pu
from core import (
    MatchConfig,
    change_map_from_result,
    combine_similarity,
    match_probability,
    result_from_probability,
    shape_reliability,
    similarity_components,
    valid_pairs,
)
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

SWEEPS = ("simplex", "oat", "dynamic")
WEIGHT_NAMES = ("alpha", "beta", "gamma")
WEIGHT_SYMBOLS = ("α (feature)", "β (position)", "γ (overlap)")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="三要素权重 α/β/γ 与动态权重参数的敏感性分析（默认验证集）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p, with_visualize=False)
    g = p.add_argument_group("扫描设置")
    g.add_argument("--sweep", nargs="+", choices=SWEEPS, default=["simplex", "oat"],
                   help="simplex：单纯形网格；oat：单因素；dynamic：动态权重参数（备用）")
    g.add_argument("--step", type=float, default=0.1, help="单纯形网格步长（需整除 1）")
    g.add_argument("--oat-values", type=float, nargs="+",
                   default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                   help="单因素扫描时被扫描权重的取值（默认权重会自动加入）")
    g.add_argument("--thresholds", type=float, nargs="+", default=None,
                   help="额外扫描的 θ；不给时只用 --match-threshold")
    g.add_argument("--dynamic-deltas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25])
    g.add_argument("--dynamic-area-scales", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    g.add_argument("--dynamic-aspect-scales", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    g.add_argument("--select-metric", choices=["iou", "f1"], default="iou")
    p.set_defaults(mode="val", output_dir="./result/weight_sensitivity", eval=True)
    return p.parse_args(argv)


# ─────────────────────────────────────────────────────────────────────────────
# 扫描设置
# ─────────────────────────────────────────────────────────────────────────────


def _r(x: float) -> float:
    return round(float(x), 6)


def _weights_of(cfg: MatchConfig) -> np.ndarray:
    w = np.array([cfg.feature_weight, cfg.position_weight, cfg.overlap_weight], dtype=float)
    return w / w.sum()


def with_weights(base: MatchConfig, w, **extra) -> MatchConfig:
    return replace(base, feature_weight=_r(w[0]), position_weight=_r(w[1]), overlap_weight=_r(w[2]), **extra)


def eval_key(cfg: MatchConfig) -> Tuple:
    """决定匹配结果的权重相关参数（相同 key 只评估一次）。δ=0 时 k_A、k_R 不影响结果。"""
    d = _r(cfg.effective_dynamic_delta)
    return (
        _r(cfg.feature_weight), _r(cfg.position_weight), _r(cfg.overlap_weight), d,
        _r(cfg.dynamic_area_scale) if d > 0 else None,
        _r(cfg.dynamic_aspect_scale) if d > 0 else None,
    )


def simplex_settings(base: MatchConfig, step: float) -> List[Dict]:
    n = int(round(1.0 / step))
    if n < 1 or abs(n * step - 1.0) > 1e-6:
        raise ValueError(f"--step 必须整除 1（如 0.1、0.125、0.05），收到 {step}")
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            w = (i / n, j / n, max(1.0 - i / n - j / n, 0.0))
            out.append({"sweep": "simplex", "point": tuple(_r(x) for x in w), "lattice": True,
                        "cfg": with_weights(base, w)})
    w0 = tuple(_r(x) for x in _weights_of(base))
    if all(s["point"] != w0 for s in out):
        out.append({"sweep": "simplex", "point": w0, "lattice": False, "cfg": with_weights(base, w0)})
    return out


def oat_settings(base: MatchConfig, values: List[float]) -> List[Dict]:
    w0 = _weights_of(base)
    out = []
    for k in range(3):
        others = [i for i in range(3) if i != k]
        share = w0[others]
        share = share / share.sum() if share.sum() > 0 else np.full(2, 0.5)
        for v in sorted({_r(v) for v in values} | {_r(w0[k])}):
            if not 0.0 <= v <= 1.0:
                continue
            w = np.zeros(3)
            w[k] = v
            w[others] = (1.0 - v) * share
            out.append({"sweep": f"oat-{WEIGHT_NAMES[k]}", "varied": k, "value": v,
                        "point": tuple(_r(x) for x in w), "cfg": with_weights(base, w)})
    return out


def dynamic_settings(base: MatchConfig, deltas, area_scales, aspect_scales) -> List[Dict]:
    out = []
    for ka in area_scales:
        for kr in aspect_scales:
            for d in deltas:
                cfg = replace(base, dynamic_weights=d > 0, dynamic_delta=_r(d),
                              dynamic_area_scale=_r(ka), dynamic_aspect_scale=_r(kr))
                out.append({"sweep": "dynamic", "delta": _r(d), "k_A": _r(ka), "k_R": _r(kr),
                            "point": tuple(_r(x) for x in _weights_of(base)), "cfg": cfg})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 评估
# ─────────────────────────────────────────────────────────────────────────────


def evaluate_pair(prepared, cfg: MatchConfig, thresholds, graph_cfg, shape) -> List[np.ndarray]:
    """一组权重设置在一对影像上的变化图（每个 θ 一张），与主流程同一实现。"""
    probs = []
    for grp in prepared:
        comps = grp["comps"]
        if cfg.effective_dynamic_delta > 0:
            kk = (cfg.dynamic_area_scale, cfg.dynamic_aspect_scale)
            if kk not in grp["shape_t"]:
                t_a, t_b = shape_reliability(grp["na"], grp["nb"], cfg)
                grp["shape_t"][kk] = 0.5 * (t_a[:, None] + t_b[None, :])
            comps = {**comps, "shape_t": grp["shape_t"][kk]}
        S = combine_similarity(comps, cfg)
        P, _, _ = match_probability(S, grp["valid"], cfg)
        probs.append((S, P))
    maps = []
    for thr in thresholds:
        cfg_t = replace(cfg, match_threshold=thr)
        change = np.zeros(shape, dtype=np.uint8)
        for grp, (S, P) in zip(prepared, probs):
            res = result_from_probability(S, P, grp["valid"], cfg_t, {"valid": grp["valid"]})
            if graph_cfg.enabled_steps:
                res, _ = graph_structure_check(
                    grp["na"], grp["nb"], res, shape, graph_cfg,
                    match_threshold=thr, similarity_floor=relax_similarity_floor(cfg_t),
                    adj_a=grp["adj_a"], adj_b=grp["adj_b"],
                )
            change |= change_map_from_result(grp["na"], grp["nb"], res, shape)
        maps.append(change)
    return maps


# ─────────────────────────────────────────────────────────────────────────────
# 输出
# ─────────────────────────────────────────────────────────────────────────────


def _metric(metrics: Dict, key: str) -> float:
    v = metrics.get(key)
    return float("nan") if v is None else float(v)


def write_csv(path: str, settings: List[Dict], thresholds, results: Dict) -> None:
    fields = ["sweep", "alpha", "beta", "gamma", "dynamic_weights", "dynamic_delta_effective",
              "dynamic_area_scale", "dynamic_aspect_scale", "match_threshold",
              "IoU", "F1", "Precision", "Recall", "OA", "Kappa"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in settings:
            cfg = s["cfg"]
            for thr in thresholds:
                m = results[(s["key"], thr)]
                w.writerow({
                    "sweep": s["sweep"], "alpha": cfg.feature_weight, "beta": cfg.position_weight,
                    "gamma": cfg.overlap_weight, "dynamic_weights": cfg.dynamic_weights,
                    "dynamic_delta_effective": _r(cfg.effective_dynamic_delta),
                    "dynamic_area_scale": cfg.dynamic_area_scale, "dynamic_aspect_scale": cfg.dynamic_aspect_scale,
                    "match_threshold": thr, **{k: m.get(k) for k in fields[9:]},
                })


def summarize(settings: List[Dict], results: Dict, theta0: float, thresholds, key: str, is_default) -> Dict:
    def val(s, thr):
        return _metric(results[(s["key"], thr)], key)

    fixed = [(val(s, theta0), s) for s in settings]
    best_v, best_s = max(fixed, key=lambda t: np.nan_to_num(t[0], nan=-1.0))
    default = [(v, s) for v, s in fixed if is_default(s)]
    out = {
        "n_settings": len(settings),
        "fixed_theta": theta0,
        "default_setting": ({k: default[0][1][k] for k in ("point", "delta", "k_A", "k_R") if k in default[0][1]}
                            if default else None),
        f"default_{key}": default[0][0] if default else None,
        f"best_{key}": best_v,
        "best_point": best_s["point"],
        "best_setting": {k: best_s[k] for k in ("delta", "k_A", "k_R", "varied", "value") if k in best_s},
        "within_1pt_of_best": int(sum(1 for v, _ in fixed if np.isfinite(v) and v >= best_v - 0.01)),
    }
    if len(thresholds) > 1:
        best_any = max(((val(s, t), t, s) for s in settings for t in thresholds),
                       key=lambda x: np.nan_to_num(x[0], nan=-1.0))
        out[f"best_{key}_any_theta"] = best_any[0]
        out["best_any_theta"] = {"point": best_any[2]["point"], "match_threshold": best_any[1]}
    return out


def plot_simplex(out_dir, settings, results, theta0, thresholds, step, base_point, key_name) -> None:
    lattice = [s for s in settings if s.get("lattice")]
    points = [s["point"] for s in lattice]
    variants = [("", lambda s, m: _metric(results[(s["key"], theta0)], m))]
    if len(thresholds) > 1:
        variants.append(("_best_theta",
                         lambda s, m: np.nanmax([_metric(results[(s["key"], t)], m) for t in thresholds])))
    for suffix, getter in variants:
        for metric, label in (("IoU", "IoU (%)"), ("F1", "F1 (%)")):
            if suffix and metric == "F1":
                continue
            vals = [getter(s, metric) for s in lattice]
            all_vals = [(getter(s, metric), s) for s in settings]
            best_v, best_s = max(all_vals, key=lambda t: np.nan_to_num(t[0], nan=-1.0))
            default_v = [v for v, s in all_vals if s["point"] == base_point]
            marks = [{"point": base_point, "marker": "o",
                      "label": f"default {base_point}: {default_v[0] * 100:.1f}" if default_v else "default"},
                     {"point": best_s["point"], "marker": "*", "label": f"best {best_s['point']}: {best_v * 100:.1f}"}]
            theta_txt = "best θ per cell" if suffix else f"θ = {theta0:g}"
            pu.ternary_heatmap(
                os.path.join(out_dir, f"ternary_{metric.lower()}{suffix}.png"), points, vals, step, label,
                title=f"{metric} over α + β + γ = 1 ({theta_txt})", marks=marks,
            )


def plot_oat(out_dir, settings, results, theta0, thresholds, base_point) -> None:
    variants = [("", lambda s, m: _metric(results[(s["key"], theta0)], m))]
    if len(thresholds) > 1:
        variants.append(("_best_theta",
                         lambda s, m: np.nanmax([_metric(results[(s["key"], t)], m) for t in thresholds])))
    for suffix, getter in variants:
        for metric in ("IoU", "F1"):
            if suffix and metric == "F1":
                continue
            series, marks = [], []
            for k in range(3):
                rows = sorted([s for s in settings if s.get("varied") == k], key=lambda s: s["value"])
                if not rows:
                    continue
                x = [s["value"] for s in rows]
                y = [getter(s, metric) * 100 for s in rows]
                series.append({"label": WEIGHT_SYMBOLS[k], "short": WEIGHT_SYMBOLS[k].split()[0], "x": x, "y": y})
                for s, yy in zip(rows, y):
                    if s["point"] == base_point:
                        marks.append({"x": s["value"], "y": yy, "label": "default weights"})
            fig, ax = pu.plt.subplots(figsize=(6.8, 4.4))
            theta_txt = "best θ per point" if suffix else f"θ = {theta0:g}"
            pu.line_chart(ax, series, "Value of the varied weight (others keep their default ratio)",
                          f"{metric} (%)", title=f"One-at-a-time weight sensitivity ({theta_txt})",
                          legend_title="Varied weight", marks=marks)
            ax.set_xlim(-0.03, 1.08)
            pu.save(fig, os.path.join(out_dir, f"oat_{metric.lower()}{suffix}.png"))


def plot_dynamic(out_dir, settings, results, theta0, args) -> None:
    krs = sorted({s["k_R"] for s in settings})
    kas = sorted({s["k_A"] for s in settings})
    fig, axes = pu.plt.subplots(1, len(krs), figsize=(4.2 * len(krs), 4.0), sharey=True, squeeze=False)
    for ax, kr in zip(axes[0], krs):
        series = []
        for ka in kas:
            rows = sorted([s for s in settings if s["k_R"] == kr and s["k_A"] == ka], key=lambda s: s["delta"])
            series.append({"label": f"k_A = {ka:g}", "x": [s["delta"] for s in rows],
                           "y": [_metric(results[(s["key"], theta0)], "IoU") * 100 for s in rows]})
        pu.line_chart(ax, series, "Max. weight shift Δ", "IoU (%)" if ax is axes[0][0] else "",
                      title=f"k_R = {kr:g}", legend_title="Area scale")
    fig.suptitle(f"Dynamic weight parameters (θ = {theta0:g}; Δ = 0 is fixed weights)", fontsize=11,
                 color=pu.TEXT)
    pu.save(fig, os.path.join(out_dir, "dynamic_iou.png"))


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.task_mode != "binary":
        raise ValueError("敏感性分析只支持二值任务（--task-mode binary）")
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.cache_dir:
        args.cache_dir = os.path.join(args.output_dir, "node_cache")

    base_cfg = match_config_from_args(args)
    graph_cfg = graph_config_from_args(args)
    theta0 = base_cfg.match_threshold
    thresholds = sorted({_r(t) for t in (args.thresholds or [])} | {_r(theta0)})
    base_point = tuple(_r(x) for x in _weights_of(base_cfg))

    settings: List[Dict] = []
    if "simplex" in args.sweep:
        settings += simplex_settings(base_cfg, args.step)
    if "oat" in args.sweep:
        settings += oat_settings(base_cfg, args.oat_values)
    if "dynamic" in args.sweep:
        settings += dynamic_settings(base_cfg, args.dynamic_deltas, args.dynamic_area_scales,
                                     args.dynamic_aspect_scales)
    unique: Dict[Tuple, MatchConfig] = {}
    for s in settings:
        s["key"] = eval_key(s["cfg"])
        unique.setdefault(s["key"], s["cfg"])

    dataset = build_dataset(args, return_binary=True, return_semantic=False)
    pipeline = build_pipeline(args)
    evaluators = {(k, t): Evaluator(num_class=2) for k in unique for t in thresholds}
    print(f"[开始] {args.mode} 集 {len(dataset)} 对 | 扫描 {args.sweep} | {len(settings)} 组设置"
          f"（去重后 {len(unique)} 组）× θ {thresholds}")
    print(f"  基准匹配参数 {base_cfg.to_dict()}")

    static_cfg = replace(base_cfg, dynamic_weights=False)
    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        img_a, img_b, gt = dataset[idx]
        shape = img_a.shape[:2]
        nodes_a_raw, nodes_b_raw = pipeline.get_raw_nodes(img_a, img_b, name=name)
        groups, _ = pipeline.prepare(nodes_a_raw, nodes_b_raw, shape)
        prepared = []
        for _, na, nb in groups:
            prepared.append({
                "na": na, "nb": nb,
                "comps": similarity_components(na, nb, shape, static_cfg),  # 不含 shape_t，按需补
                "shape_t": {},
                "valid": valid_pairs(na, nb, base_cfg),
                "adj_a": build_adjacency(na, graph_cfg) if graph_cfg.enabled_steps else None,
                "adj_b": build_adjacency(nb, graph_cfg) if graph_cfg.enabled_steps else None,
            })
        gt_i = gt.astype(int)
        for key, cfg in unique.items():
            for thr, change in zip(thresholds, evaluate_pair(prepared, cfg, thresholds, graph_cfg, shape)):
                evaluators[(key, thr)].add_batch(gt_i, change.astype(int))
        if (idx + 1) % 10 == 0 or idx + 1 == len(dataset):
            print(f"  进度 {idx + 1}/{len(dataset)}")

    results = {k: binary_metrics(ev) for k, ev in evaluators.items()}
    write_csv(os.path.join(args.output_dir, "weight_sensitivity.csv"), settings, thresholds, results)

    metric_key = "IoU" if args.select_metric == "iou" else "F1"
    summary = {"selected_on": f"{args.data_root} [{args.mode}]", "select_metric": metric_key,
               "thresholds": thresholds, "base_match_config": base_cfg.to_dict()}
    groups_by_sweep = {
        "simplex": [s for s in settings if s["sweep"] == "simplex"],
        "oat": [s for s in settings if s["sweep"].startswith("oat")],
        "dynamic": [s for s in settings if s["sweep"] == "dynamic"],
    }
    base_delta = _r(base_cfg.dynamic_delta) if base_cfg.dynamic_weights else 0.0
    is_default = {
        "simplex": lambda s: s["point"] == base_point,
        "oat": lambda s: s["point"] == base_point,
        "dynamic": lambda s: s["delta"] == base_delta and (
            base_delta == 0 or (s["k_A"] == _r(base_cfg.dynamic_area_scale)
                                and s["k_R"] == _r(base_cfg.dynamic_aspect_scale))),
    }
    for sweep, rows in groups_by_sweep.items():
        if rows:
            summary[sweep] = summarize(rows, results, theta0, thresholds, metric_key, is_default[sweep])
    if groups_by_sweep["simplex"]:
        plot_simplex(args.output_dir, groups_by_sweep["simplex"], results, theta0, thresholds, args.step,
                     base_point, metric_key)
    if groups_by_sweep["oat"]:
        plot_oat(args.output_dir, groups_by_sweep["oat"], results, theta0, thresholds, base_point)
    if groups_by_sweep["dynamic"]:
        plot_dynamic(args.output_dir, groups_by_sweep["dynamic"], results, theta0, args)

    with open(os.path.join(args.output_dir, "weight_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    save_run_config(args, args.output_dir, {"summary": summary})
    for sweep in ("simplex", "oat", "dynamic"):
        if sweep in summary:
            s = summary[sweep]
            print(f"[{sweep}] 默认 {metric_key}={s.get(f'default_{metric_key}')} | 最优 {metric_key}="
                  f"{s[f'best_{metric_key}']:.4f} @ {s['best_point']} {s['best_setting']} | "
                  f"与最优相差 ≤1 点的组合 {s['within_1pt_of_best']}/{s['n_settings']}")
    print(f"[完成] 结果写入 {args.output_dir}")


if __name__ == "__main__":
    main()
