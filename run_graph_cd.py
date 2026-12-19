from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from candidate_opt import CandidateConfig
from core import ASSIGNMENTS, MATCHING_METHODS, OVERLAP_MODES, POSITION_NORMS, MatchConfig
from graph_check import GRAPH_STEPS, GraphCheckConfig, with_steps as graph_with_steps
from pipeline import FLOWS, GraphCDPipeline, semantic_maps
from second_binary import CLASSES, COLORMAP, DEFAULT_PROMPTS, ChangeDetectionPairDataset
from utils_eval import (
    AUDIT_REASONS,
    Evaluator,
    Pixel_evaluation,
    Semantic_metrics_evaluation,
    binary_metrics,
    decision_audit,
    merge_audit,
)

def add_data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("数据")
    g.add_argument("--data-root", required=True, help="数据根目录（<root>/<mode>/A,B,label...）")
    g.add_argument("--mode", default="test", help="数据划分: train / val / test")
    g.add_argument("--list-file", default=None, help="只评估该文件中列出的样本（每行一个文件名）")
    g.add_argument("--limit", type=int, default=0, help=">0 时只跑前 N 对")
    g.add_argument("--rgb-label", action="store_true", help="二值标签为 SECOND 调色板彩色图")
    g.add_argument(
        "--prompts",
        nargs="+",
        default=list(DEFAULT_PROMPTS),
        help="开放词汇提示词（可多个，含空格需加引号）。默认 SECOND 六类；建筑数据集请用 --prompts building",
    )

def add_sam3_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("SAM 3")
    g.add_argument("--sam3-ckpt", required=True, help="SAM 3 权重路径")
    g.add_argument("--device", default="cuda")
    g.add_argument("--resolution", type=int, default=1008, help="SAM 3 输入分辨率")
    g.add_argument("--confidence-threshold", type=float, default=0.5, help="SAM 3 候选掩码置信度阈值")
    g.add_argument("--window-size", type=int, default=0,
                   help="SAM 3 滑窗边长（0 = 不滑窗，整图推理）；512 表示每个窗口 512×512")
    g.add_argument("--window-stride", type=int, default=0,
                   help="滑窗步长（0 = 窗口的一半）")
    g.add_argument("--merge-iou", type=float, default=0.5,
                   help="跨窗口 / 跨提示词实例合并的 IoU 阈值")
    g.add_argument("--merge-containment", type=float, default=0.8,
                   help="跨窗口 / 跨提示词实例合并的包含率阈值")
    g.add_argument("--no-merge-prompts", dest="merge_prompts", action="store_false",
                   help="不同提示词分别保留类别（默认合并为第一个提示词，汇总成一张掩码图）")
    g.add_argument("--feature-key", default="backbone_fpn", help="对象特征所用的 backbone 输出键")
    g.add_argument("--cache-dir", default=None, help="候选节点缓存目录（跳过重复的 SAM 3 推理）")

def add_candidate_args(p: argparse.ArgumentParser, modules: bool = True) -> None:

    d = CandidateConfig()
    g = p.add_argument_group("候选掩码优化（candidate_opt.py）")
    if modules:
        g.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=d.dedup,
                       help="同一时相内的包含关系去重 + NMS")
        g.add_argument("--dbscan", action=argparse.BooleanOptionalAction, default=d.dbscan,
                       help="DBSCAN 离群候选剔除")
    g.add_argument("--filter-containment", type=float, default=d.containment_thresh)
    g.add_argument("--filter-nms-iou", type=float, default=d.nms_iou_thresh)
    g.add_argument("--dbscan-eps", type=float, default=d.dbscan_eps, help="DBSCAN 邻域半径（特征空间单位）")
    g.add_argument("--dbscan-min-samples", type=int, default=d.dbscan_min_samples)
    g.add_argument("--dbscan-position-weight", type=float, default=d.position_weight,
                   help="质心位置特征权重（0 = 不利用空间信息）")
    g.add_argument("--outlier-area-ratio", type=float, default=d.small_area_ratio)
    g.add_argument("--outlier-aspect-ratio", type=float, default=d.long_aspect_ratio)
    g.add_argument("--outlier-compact-ratio", type=float, default=d.low_compact_ratio)
    g.add_argument("--outlier-keep-score", type=float, default=d.keep_score_thresh)

def add_matching_args(p: argparse.ArgumentParser) -> None:
    d = MatchConfig()
    g = p.add_argument_group("跨时相匹配（core.py 的 MatchConfig）")
    g.add_argument("--feature-weight", type=float, default=d.feature_weight, help="α 特征相似度权重")
    g.add_argument("--position-weight", type=float, default=d.position_weight, help="β 位置相似度权重（基准值）")
    g.add_argument("--overlap-weight", type=float, default=d.overlap_weight, help="γ 重叠度权重（基准值）")
    g.add_argument("--dynamic-weights", action=argparse.BooleanOptionalAction, default=d.dynamic_weights,
                   help="依据面积 / 长宽比（以 DBSCAN 主体簇为参照）动态调整 β、γ")
    g.add_argument("--dynamic-delta", type=float, default=d.dynamic_delta, help="Δ β、γ 的最大调整量")
    g.add_argument("--dynamic-area-scale", type=float, default=d.dynamic_area_scale,
                   help="k_A 面积为参照的 k_A 倍记为 ±1")
    g.add_argument("--dynamic-aspect-scale", type=float, default=d.dynamic_aspect_scale,
                   help="k_R 长宽比为参照的 k_R 倍记为 +1")
    g.add_argument("--position-norm", choices=POSITION_NORMS, default=d.position_norm,
                   help="位置距离归一化：object = κ×(等效半径之和)；diag = 影像对角线（原稿式(3)）")
    g.add_argument("--position-radius-factor", type=float, default=d.position_radius_factor,
                   help="κ（仅 --position-norm object）")
    g.add_argument("--overlap-mode", choices=OVERLAP_MODES, default=d.overlap_mode)
    g.add_argument("--iou-upper", type=float, default=d.iou_upper, help="条件①: IoU < 该值")
    g.add_argument("--containment-lower", type=float, default=d.containment_lower, help="条件②: max(C) ≥ 该值")
    g.add_argument("--area-ratio-lower", type=float, default=d.area_ratio_lower, help="条件③: 面积比 ≥ 该值（0 关闭）")
    g.add_argument("--matching", choices=MATCHING_METHODS, default=d.matching,
                   help="匹配方法：sinkhorn（默认）/ direct / greedy / hungarian")
    g.add_argument("--temperature", type=float, default=d.temperature, help="τ 温度系数")
    g.add_argument("--sinkhorn-iters", type=int, default=d.sinkhorn_iters)
    g.add_argument("--dustbin", action=argparse.BooleanOptionalAction, default=d.use_dustbin,
                   help="虚拟节点（--no-dustbin 关闭，仅作消融）")
    g.add_argument("--dustbin-score", type=float, default=d.dustbin_score, help="z 虚拟节点得分")
    g.add_argument("--match-threshold", type=float, default=d.match_threshold, help="θ 匹配概率阈值")
    g.add_argument("--assignment", choices=ASSIGNMENTS, default=d.assignment,
                   help="Sinkhorn 内部的分��方式：one_to_many（默认，允许一对多/多对一）/ greedy / hungarian / mutual")
    g.add_argument("--allow-cross-label", action="store_true", help="允许不同提示词的节点相互匹配")

    g.add_argument("--second-order-weight", type=float, default=d.second_order_weight,
                   help="λ：邻域相对位移一致性二阶项权重（0 = 关闭，退化为原一阶方法）")
    g.add_argument("--second-order-iters", type=int, default=d.second_order_iters,
                   help="渐进分配轮数 T")
    g.add_argument("--second-order-anneal", action=argparse.BooleanOptionalAction, default=d.second_order_anneal,
                   help="λ_t 从 λ/T 线性升到 λ（关闭则每轮都用 λ）")
    g.add_argument("--second-order-scale", type=float, default=d.second_order_scale,
                   help="σ 倍率：σ = scale × max(0.5·邻域间距, 0.75·等效半径, 1)")
    g.add_argument("--second-order-symmetric", action=argparse.BooleanOptionalAction, default=d.second_order_symmetric,
                   help="两个时相的邻域位移场都用于二阶项（取平均）")
    g.add_argument("--second-order-neighbors", type=int, default=d.second_order_neighbors,
                   help="参与二阶项的邻居数")
    g.add_argument("--second-order-adjacency-factor", type=float, default=d.second_order_adjacency_factor,
                   help="二阶项邻接条件：质心距离 ≤ 该值 × (r_i + r_k)")
    g.add_argument("--second-order-center", action=argparse.BooleanOptionalAction, default=d.second_order_center,
                   help="R 按行去均值：只修正同一节点各候选之间的排序，不整体抬高得分")

def add_graph_args(p: argparse.ArgumentParser) -> None:
    d = GraphCheckConfig()
    g = p.add_argument_group("图结构一致性校验（graph_check.py）")
    g.add_argument("--graph-steps", nargs="+", choices=list(GRAPH_STEPS) + ["none"], default=list(GRAPH_STEPS),
                   help="要运行的步骤；none = 关闭整个校验")
    g.add_argument("--adjacency-factor", type=float, default=d.adjacency_factor)
    g.add_argument("--max-neighbors", type=int, default=d.max_neighbors)
    g.add_argument("--min-neighbors", type=int, default=d.min_neighbors)
    g.add_argument("--shift-tolerance", type=float, default=d.shift_tolerance)
    g.add_argument("--shift-spread-floor", type=float, default=d.shift_spread_floor)
    g.add_argument("--relaxed-ratio", type=float, default=d.relaxed_ratio)
    g.add_argument("--relaxed-min", type=float, default=d.relaxed_min)
    g.add_argument("--relaxed-mutual-best", action=argparse.BooleanOptionalAction, default=d.relaxed_mutual_best)
    g.add_argument("--cover-ratio", type=float, default=d.cover_ratio)
    g.add_argument("--noise-area-ratio", type=float, default=d.noise_area_ratio)
    g.add_argument("--noise-small-relative", type=float, default=d.noise_small_relative)
    g.add_argument("--noise-score-thresh", type=float, default=d.noise_score_thresh)

def add_flow_args(p: argparse.ArgumentParser, with_visualize: bool = True) -> None:
    g = p.add_argument_group("流程与输出")
    g.add_argument("--task-mode", choices=["binary", "semantic"], default="binary")
    g.add_argument("--binary-keyword-flow", choices=FLOWS, default="aggregated")
    g.add_argument("--output-dir", default="./result/graph_cd")
    g.add_argument("--eval", action="store_true", help="计算评估指标")
    if with_visualize:
        g.add_argument("--visualize", action="store_true", help="额外输出可视化结果（visualize_cd.py）")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="OgmOVCD: SAM 3 + 对象匹配的开放词汇变化检测（参数说明见文件头部）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_data_args(p)
    add_sam3_args(p)
    add_candidate_args(p)
    add_matching_args(p)
    add_graph_args(p)
    add_flow_args(p)
    return p

def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)

def match_config_from_args(args: argparse.Namespace) -> MatchConfig:
    cfg = MatchConfig(
        feature_weight=args.feature_weight,
        position_weight=args.position_weight,
        overlap_weight=args.overlap_weight,
        dynamic_weights=args.dynamic_weights,
        dynamic_delta=args.dynamic_delta,
        dynamic_area_scale=args.dynamic_area_scale,
        dynamic_aspect_scale=args.dynamic_aspect_scale,
        position_norm=args.position_norm,
        position_radius_factor=args.position_radius_factor,
        overlap_mode=args.overlap_mode,
        iou_upper=args.iou_upper,
        containment_lower=args.containment_lower,
        area_ratio_lower=args.area_ratio_lower,
        matching=args.matching,
        temperature=args.temperature,
        sinkhorn_iters=args.sinkhorn_iters,
        use_dustbin=args.dustbin,
        dustbin_score=args.dustbin_score,
        match_threshold=args.match_threshold,
        assignment=args.assignment,
        allow_cross_label=args.allow_cross_label,
        second_order_weight=getattr(args, "second_order_weight", 0.0),
        second_order_iters=getattr(args, "second_order_iters", 3),
        second_order_anneal=getattr(args, "second_order_anneal", True),
        second_order_scale=getattr(args, "second_order_scale", 1.0),
        second_order_symmetric=getattr(args, "second_order_symmetric", True),
        second_order_neighbors=getattr(args, "second_order_neighbors", 8),
        second_order_adjacency_factor=getattr(args, "second_order_adjacency_factor", 6.0),
        second_order_center=getattr(args, "second_order_center", False),
    )
    if abs(cfg.weight_sum - 1.0) > 1e-6 and cfg.use_dustbin and cfg.matching == "sinkhorn":
        print(
            f"[提示] α+β+γ={cfg.weight_sum:g}≠1，S 不在 [0,1] 内，虚拟节点得分 z={cfg.dustbin_score:g} "
            "需相应调整（等价于把 z 与 τ 同乘以权重和）。"
        )
    return cfg

def candidate_config_from_args(args: argparse.Namespace) -> CandidateConfig:
    if not hasattr(args, "dedup"):
        return CandidateConfig(dedup=False, dbscan=False)
    return CandidateConfig(
        dedup=args.dedup,
        dbscan=args.dbscan,
        containment_thresh=args.filter_containment,
        nms_iou_thresh=args.filter_nms_iou,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        position_weight=args.dbscan_position_weight,
        small_area_ratio=args.outlier_area_ratio,
        long_aspect_ratio=args.outlier_aspect_ratio,
        low_compact_ratio=args.outlier_compact_ratio,
        keep_score_thresh=args.outlier_keep_score,
    )

def graph_config_from_args(args: argparse.Namespace) -> GraphCheckConfig:
    if not hasattr(args, "graph_steps"):
        return GraphCheckConfig(relax=False, cover=False, noise=False)
    cfg = GraphCheckConfig(
        adjacency_factor=args.adjacency_factor,
        max_neighbors=args.max_neighbors,
        min_neighbors=args.min_neighbors,
        shift_tolerance=args.shift_tolerance,
        shift_spread_floor=args.shift_spread_floor,
        relaxed_ratio=args.relaxed_ratio,
        relaxed_min=args.relaxed_min,
        relaxed_mutual_best=args.relaxed_mutual_best,
        cover_ratio=args.cover_ratio,
        noise_area_ratio=args.noise_area_ratio,
        noise_small_relative=args.noise_small_relative,
        noise_score_thresh=args.noise_score_thresh,
    )
    steps = [] if "none" in args.graph_steps else args.graph_steps
    return graph_with_steps(cfg, steps)

def build_dataset(args: argparse.Namespace, return_binary: bool, return_semantic: bool) -> ChangeDetectionPairDataset:
    return ChangeDetectionPairDataset(
        root=args.data_root,
        mode=args.mode,
        rgb_label=args.rgb_label,
        return_binary=return_binary,
        return_semantic=return_semantic,
        list_file=args.list_file,
        limit=args.limit,
    )

def build_pipeline(args: argparse.Namespace) -> GraphCDPipeline:
    return GraphCDPipeline(
        sam3_checkpoint=args.sam3_ckpt,
        prompts=args.prompts,
        match_cfg=match_config_from_args(args),
        candidate_cfg=candidate_config_from_args(args),
        graph_cfg=graph_config_from_args(args),
        device=args.device,
        resolution=args.resolution,
        confidence_threshold=args.confidence_threshold,
        feature_key=args.feature_key,
        window_size=args.window_size,
        window_stride=args.window_stride,
        merge_iou=args.merge_iou,
        merge_containment=args.merge_containment,
        merge_prompts=args.merge_prompts,
        flow=args.binary_keyword_flow,
        cache_dir=args.cache_dir,
    )

def semantic_class_index(prompts: Sequence[str]) -> Dict[str, int]:

    mapping = {}
    for i, p in enumerate(prompts):
        mapping[p] = CLASSES.index(p) if p in CLASSES else i + 1
    return mapping

def save_run_config(
    args: argparse.Namespace,
    output_dir: str,
    extra: Optional[Dict] = None,
    filename: str = "run_config.json",
) -> str:

    os.makedirs(output_dir, exist_ok=True)
    record = {
        "time": _dt.datetime.now().isoformat(timespec="seconds"),
        "args": {k: v for k, v in vars(args).items()},
    }
    if hasattr(args, "feature_weight"):
        record["match_config"] = match_config_from_args(args).to_dict()
    if hasattr(args, "dbscan_eps"):
        record["candidate_config"] = candidate_config_from_args(args).to_dict()
    if hasattr(args, "graph_steps"):
        record["graph_config"] = graph_config_from_args(args).to_dict()
    if extra:
        record.update(extra)
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, default=str)
    return path

def index_to_color(index_map: np.ndarray) -> np.ndarray:
    cmap = np.asarray(COLORMAP, dtype=np.uint8)
    return cmap[np.clip(index_map.astype(np.int64), 0, len(cmap) - 1)]

def timing_summary(times: Dict[str, List[float]], sizes: Dict[str, int], n_pairs: int, pipeline) -> Dict:

    def mean(v):
        return round(float(np.mean(v)), 4) if v else None

    out = {
        "pairs": n_pairs,
        "sam3_pairs_inferred": len(times["sam3"]),
        "sam3_s_per_pair_mean": mean(times["sam3"]),
        "sam3_s_per_pair_median": round(float(np.median(times["sam3"])), 4) if times["sam3"] else None,
        "model_load_s": None if pipeline.model_load_seconds is None else round(pipeline.model_load_seconds, 2),
        "candidate_s_per_pair": mean(times["candidate"]),
        "match_s_per_pair": mean(times["match"]),
        "graph_s_per_pair": mean(times["graph"]),
        "post_sam3_s_per_pair": round(sum(mean(times[k]) or 0.0 for k in ("candidate", "match", "graph")), 4),
        "raw_candidates_per_pair": round(sizes["raw_nodes"] / max(n_pairs, 1), 1),
        "similarity_entries_per_pair": round(sizes["nm"] / max(n_pairs, 1), 1),
        "gpu": None,
        "gpu_peak_mem_MB": None,
    }
    if getattr(pipeline, "_segmenter", None) is not None:
        try:
            import torch

            if torch.cuda.is_available():
                out["gpu"] = torch.cuda.get_device_name(0)
                out["gpu_peak_mem_MB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        except Exception:
            pass
    return out

def print_audit(audit: Dict, gt_change_px: int) -> None:

    rows = audit.get("_all", {})
    if not rows:
        return
    print(f"[决定核查] 真实变化像素 {gt_change_px}；n_on_change = 掩码 ≥50% 在真实变化区的候选数；"
          "lost_px = 因该决定而漏检的像素")
    for reason in AUDIT_REASONS:
        if reason in rows:
            r = rows[reason]
            share = 100.0 * r["lost_px"] / gt_change_px if gt_change_px else 0.0
            print(f"  {reason:9s} n={r['n']:6d}  n_on_change={r['n_on_change']:5d}  lost_px={r['lost_px']} ({share:.2f}%)")

def main() -> None:
    args = parse_args()
    if args.visualize:
        from visualize_cd import run_visualization

        run_visualization(args)
        return

    binary = args.task_mode == "binary"
    dataset = build_dataset(args, return_binary=args.eval and binary, return_semantic=args.eval and not binary)
    pipeline = build_pipeline(args)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[OgmOVCD] {len(dataset)} 对影像 | 提示词 {args.prompts}")
    print(f"  匹配参数 {pipeline.match_cfg.to_dict()}")
    print(f"  候选优化 {pipeline.candidate_cfg.to_dict()}")
    print(f"  结构校验 {pipeline.graph_cfg.to_dict()}")

    evaluator = Evaluator(num_class=2) if (args.eval and binary) else None
    sem_eval_t1 = Evaluator(num_class=len(CLASSES)) if (args.eval and not binary) else None
    sem_eval_t2 = Evaluator(num_class=len(CLASSES)) if (args.eval and not binary) else None
    class_to_idx = semantic_class_index(args.prompts)
    sem_t1_dir = os.path.join(args.output_dir, "semantic_t1")
    sem_t2_dir = os.path.join(args.output_dir, "semantic_t2")
    if not binary:
        os.makedirs(sem_t1_dir, exist_ok=True)
        os.makedirs(sem_t2_dir, exist_ok=True)

    totals: Dict[str, int] = {}
    audit: Dict = {}
    gt_change_px = 0
    times: Dict[str, List[float]] = {k: [] for k in ("sam3", "candidate", "match", "graph")}
    sizes: Dict[str, int] = {"raw_nodes": 0, "nm": 0}
    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        sample = dataset[idx]
        img_a, img_b = sample[0], sample[1]
        out = pipeline.infer_pair_details(img_a, img_b, name=name)
        for k, v in out.stats.items():
            totals[k] = totals.get(k, 0) + int(v)
        totals["nodes"] = totals.get("nodes", 0) + len(out.nodes_a) + len(out.nodes_b)
        totals["candidate_rejected"] = totals.get("candidate_rejected", 0) + len(out.rejected_a) + len(out.rejected_b)
        for k in times:
            if out.timing.get(k) is not None:
                times[k].append(float(out.timing[k]))
        for k in sizes:
            sizes[k] += int(out.timing.get(k) or 0)
        if args.eval:
            gt_change = sample[2] if binary else (sample[2] != sample[3])
            gt_change_px += int(np.count_nonzero(gt_change))
            merge_audit(audit, decision_audit(
                out.nodes_a, out.result.state_a, out.nodes_b, out.result.state_b,
                list(out.rejected_a) + list(out.rejected_b), out.change_map, gt_change,
            ))

        if binary:
            cv2.imwrite(os.path.join(args.output_dir, name), out.change_map.astype(np.uint8) * 255)
            if evaluator is not None:
                evaluator.add_batch(sample[2].astype(int), out.change_map.astype(int))
        else:
            pred_a, pred_b = semantic_maps(out, img_a.shape[:2], class_to_idx)
            cv2.imwrite(os.path.join(sem_t1_dir, name), cv2.cvtColor(index_to_color(pred_a), cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(sem_t2_dir, name), cv2.cvtColor(index_to_color(pred_b), cv2.COLOR_RGB2BGR))
            if sem_eval_t1 is not None:
                gt_a, gt_b = sample[2], sample[3]
                gt_change = gt_a != gt_b
                sem_eval_t1.add_batch(np.where(gt_change, gt_a, 0).astype(int), pred_a.astype(int))
                sem_eval_t2.add_batch(np.where(gt_change, gt_b, 0).astype(int), pred_b.astype(int))

        if (idx + 1) % 20 == 0 or idx + 1 == len(dataset):
            print(f"  进度 {idx + 1}/{len(dataset)}")

    extra = {"num_pairs": len(dataset), "stats": totals,
             "timing": timing_summary(times, sizes, len(dataset), pipeline)}
    if args.eval:
        extra["audit"] = {"gt_change_px": gt_change_px, "by_label": audit}
        print_audit(audit, gt_change_px)
        result_name = os.path.join(args.output_dir, f"{args.mode}_EvaResults.txt")
        if evaluator is not None:
            Pixel_evaluation(evaluator, result_name, PixelEva=True)
            extra["metrics"] = binary_metrics(evaluator)
        elif sem_eval_t1 is not None:
            Semantic_metrics_evaluation(sem_eval_t1, sem_eval_t2, CLASSES, result_name)
    print(f"[统计] {totals}")
    print(f"[耗时] {extra['timing']}")
    print(f"[完成] 参数与结果已写入 {save_run_config(args, args.output_dir, extra)}")

if __name__ == "__main__":
    main()
