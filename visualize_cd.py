"""
visualize_cd.py —— 可视化输出（run_graph_cd.py --visualize 时调用，也可单独运行，参数与 run_graph_cd.py 完全相同）

与评估使用同一条代码路径（GraphCDPipeline.infer_pair_details），保证可视化与指标一致。
输出（<output-dir>/）：
  CD/<name>.png                      二值变化图（最终判为变化的未匹配对象掩码并集）
  sam/<prompt>/<stem>_A|B.png        各提示词的候选掩码轮廓（候选掩码优化之后）
  sam/<stem>_A|B.png                 全部提示词叠加
  candidates/<stem>_rejected.png     被候选掩码优化剔除的候选（去重 / DBSCAN，洋红色）
  important/<stem>/k.png             第 k 对匹配对象的左右对照
  important/<stem>/overall.png       全部匹配连线
  important/<stem>/states.png        逐节点最终状态（见下方配色）
  important/<stem>/match_matrix.txt  P、S 及各分量、逐节点状态

状态配色：
  匹配成功 蓝 | relax 恢复 绿 | 被合并/拆分覆盖 青 | 结构变化（保留变化）红 | 孤立小目标 灰
  候选优化剔除 洋红

示例
  python run_graph_cd.py --data-root /root/autodl-tmp/LEVIR-CD --mode test --prompts building \\
      --sam3-ckpt /root/autodl-tmp/sam3_graph/sam3/model/sam3.pt --cache-dir ./cache/LEVIR-CD_test \\
      --output-dir ./result/LEVIR-CD_vis --eval --visualize --limit 20
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

# 提示词 → 轮廓颜色（BGR）；未列出的提示词使用 DEFAULT_COLOR
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "water": (255, 80, 40),
    "ground": (80, 128, 128),
    "low vegetation": (40, 180, 40),
    "tree": (0, 200, 80),
    "building": (40, 40, 200),
    "sports field": (40, 200, 230),
}
DEFAULT_COLOR = (0, 255, 255)
STATE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "matched": (255, 128, 0),    # 蓝：匹配成功
    "recovered": (0, 200, 0),    # 绿：放宽阈值恢复为未变化
    "covered": (200, 200, 0),    # 青：被另一时相同类对象覆盖
    "changed": (0, 0, 255),      # 红：结构变化（保留变化）
    "noise": (150, 150, 150),    # 灰：孤立小目标 / 低可信候选
}
REJECTED_COLOR = (255, 0, 255)   # 洋红：候选优化剔除

CONTOUR_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1


def color_of(label: str) -> Tuple[int, int, int]:
    return CLASS_COLORS_BGR.get(label, DEFAULT_COLOR)


def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img[:, :, :3][:, :, ::-1].copy()


def draw_mask_contour(img: np.ndarray, mask: np.ndarray, text: Optional[str], color_bgr: Tuple[int, int, int]) -> np.ndarray:
    vis = img.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, color_bgr, CONTOUR_THICKNESS)
    ys, xs = np.nonzero(mask)
    if text and xs.size:
        cx, cy = int(xs.mean()), int(ys.mean())
        (tw, th), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
        tx = max(0, min(cx - tw // 2, vis.shape[1] - tw - 1))
        ty = max(th + 2, min(cy, vis.shape[0] - 4))
        cv2.rectangle(vis, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (0, 0, 0), -1)
        cv2.putText(vis, text, (tx, ty), FONT, FONT_SCALE, color_bgr, FONT_THICKNESS, cv2.LINE_AA)
    return vis


def save_sam_results(img_bgr: np.ndarray, nodes: Sequence, prompts: Sequence[str], img_name: str, suffix: str, sam_dir: str) -> None:
    stem = os.path.splitext(img_name)[0]
    combined = img_bgr.copy()
    for prompt in prompts:
        cls_dir = os.path.join(sam_dir, prompt.replace(" ", "_"))
        os.makedirs(cls_dir, exist_ok=True)
        vis = img_bgr.copy()
        for node in nodes:
            if node.label == prompt:
                text = f"{node.label} {node.score:.2f}" + ("  outlier" if getattr(node, "outlier", False) else "")
                vis = draw_mask_contour(vis, node.mask, text, color_of(node.label))
                combined = draw_mask_contour(combined, node.mask, text, color_of(node.label))
        cv2.imwrite(os.path.join(cls_dir, f"{stem}_{suffix}.png"), vis)
    cv2.imwrite(os.path.join(sam_dir, f"{stem}_{suffix}.png"), combined)


def save_rejected(img_bgr: np.ndarray, rejected: Sequence, img_name: str, out_dir: str) -> None:
    if not rejected:
        return
    os.makedirs(out_dir, exist_ok=True)
    vis = img_bgr.copy()
    for node in rejected:
        vis = draw_mask_contour(vis, node.mask, f"removed {node.score:.2f}", REJECTED_COLOR)
    cv2.imwrite(os.path.join(out_dir, f"{os.path.splitext(img_name)[0]}_rejected.png"), vis)


def _write_matrix(f, title: str, mat: np.ndarray, nodes_a: Sequence, nodes_b: Sequence, fmt: str = "{:.4f}") -> None:
    f.write(f"# {title}\n")
    f.write("\t".join(["A\\B"] + [f"B{j}({n.label})" for j, n in enumerate(nodes_b)]) + "\n")
    for i, n in enumerate(nodes_a):
        f.write("\t".join([f"A{i}({n.label})"] + [fmt.format(mat[i, j]) for j in range(len(nodes_b))]) + "\n")
    f.write("\n")


def save_important_results(img_a_bgr: np.ndarray, img_b_bgr: np.ndarray, out, img_name: str, important_dir: str) -> None:
    nodes_a, nodes_b, r = out.nodes_a, out.nodes_b, out.result
    pair_dir = os.path.join(important_dir, os.path.splitext(img_name)[0])
    os.makedirs(pair_dir, exist_ok=True)
    ha, wa = img_a_bgr.shape[:2]
    hb, wb = img_b_bgr.shape[:2]
    h = max(ha, hb)

    with open(os.path.join(pair_dir, "match_matrix.txt"), "w", encoding="utf-8") as f:
        if not nodes_a or not nodes_b:
            f.write(f"# 至少一个时相没有候选对象：A={len(nodes_a)}, B={len(nodes_b)}\n")
        else:
            f.write(f"# 匹配对 (A, B, P): {[(i, j, round(float(r.P[i, j]), 4)) for i, j in r.pairs]}\n\n")
            _write_matrix(f, "P 匹配概率", r.P, nodes_a, nodes_b)
            _write_matrix(f, "S 综合相似度", r.S, nodes_a, nodes_b)
            for key in ("feat", "pos", "iou", "overlap", "shape_t", "beta", "gamma"):
                if key in r.components:
                    _write_matrix(f, f"分量 {key}", r.components[key], nodes_a, nodes_b)
            if "overlap_activated" in r.components:
                _write_matrix(f, "改进重叠度是否激活 (1=用包含率替代 IoU)", r.components["overlap_activated"].astype(int), nodes_a, nodes_b, "{}")
            if r.unmatched_prob_a is not None:
                f.write("# 流向虚拟节点的概率\n")
                f.write("A: " + " ".join(f"{v:.4f}" for v in r.unmatched_prob_a) + "\n")
                f.write("B: " + " ".join(f"{v:.4f}" for v in r.unmatched_prob_b) + "\n")
        f.write("# 逐节点状态\n")
        f.write("A: " + " ".join(f"{i}:{s}" for i, s in enumerate(r.state_a)) + "\n")
        f.write("B: " + " ".join(f"{j}:{s}" for j, s in enumerate(r.state_b)) + "\n")

    def _panel(img: np.ndarray, width: int) -> np.ndarray:
        canvas = np.zeros((h, width, 3), dtype=np.uint8)
        canvas[: img.shape[0]] = img
        return canvas

    for k, (i, j) in enumerate(r.pairs, start=1):
        va = draw_mask_contour(img_a_bgr, nodes_a[i].mask, f"P={r.P[i, j]:.2f}", color_of(nodes_a[i].label))
        vb = draw_mask_contour(img_b_bgr, nodes_b[j].mask, None, color_of(nodes_b[j].label))
        cv2.imwrite(os.path.join(pair_dir, f"{k}.png"), np.concatenate([_panel(va, wa), _panel(vb, wb)], axis=1))

    gap = 60
    panel_a, panel_b = _panel(img_a_bgr, wa), _panel(img_b_bgr, wb)
    for i, j in r.pairs:
        panel_a = draw_mask_contour(panel_a, nodes_a[i].mask, None, color_of(nodes_a[i].label))
        panel_b = draw_mask_contour(panel_b, nodes_b[j].mask, None, color_of(nodes_b[j].label))
    canvas = np.zeros((h, wa + gap + wb, 3), dtype=np.uint8)
    canvas[:, :wa], canvas[:, wa + gap :] = panel_a, panel_b
    for i, j in r.pairs:
        pa = (int(nodes_a[i].centroid[0]), int(nodes_a[i].centroid[1]))
        pb = (int(nodes_b[j].centroid[0]) + wa + gap, int(nodes_b[j].centroid[1]))
        cv2.arrowedLine(canvas, pa, pb, color_of(nodes_a[i].label), 2, tipLength=0.03, line_type=cv2.LINE_AA)
    cv2.imwrite(os.path.join(pair_dir, "overall.png"), canvas)

    # 逐节点最终状态（区分 matched / recovered / covered / changed / noise）
    sa, sb = _panel(img_a_bgr, wa), _panel(img_b_bgr, wb)
    for i, node in enumerate(nodes_a):
        sa = draw_mask_contour(sa, node.mask, str(r.state_a[i]), STATE_COLORS.get(str(r.state_a[i]), DEFAULT_COLOR))
    for j, node in enumerate(nodes_b):
        sb = draw_mask_contour(sb, node.mask, str(r.state_b[j]), STATE_COLORS.get(str(r.state_b[j]), DEFAULT_COLOR))
    cv2.imwrite(
        os.path.join(pair_dir, "states.png"),
        np.concatenate([sa, np.zeros((h, gap, 3), np.uint8), sb], axis=1),
    )


def run_visualization(args) -> None:
    """args 为 run_graph_cd.parse_args() 的结果。"""
    from run_graph_cd import build_dataset, build_pipeline, save_run_config
    from utils_eval import Evaluator, Pixel_evaluation, binary_metrics

    binary = getattr(args, "task_mode", "binary") == "binary"
    dataset = build_dataset(args, return_binary=args.eval and binary, return_semantic=args.eval and not binary)
    pipeline = build_pipeline(args)

    cd_dir = os.path.join(args.output_dir, "CD")
    sam_dir = os.path.join(args.output_dir, "sam")
    cand_dir = os.path.join(args.output_dir, "candidates")
    important_dir = os.path.join(args.output_dir, "important")
    for d in (cd_dir, sam_dir, important_dir):
        os.makedirs(d, exist_ok=True)
    evaluator = Evaluator(num_class=2) if args.eval else None
    totals: Dict[str, int] = {}

    for idx in range(len(dataset)):
        name = dataset.get_mask_name(idx)
        print(f"[visualize {idx + 1}/{len(dataset)}] {name}")
        sample = dataset[idx]
        img_a, img_b = sample[0], sample[1]
        out = pipeline.infer_pair_details(img_a, img_b, name=name)
        for k, v in out.stats.items():
            totals[k] = totals.get(k, 0) + int(v)
        img_a_bgr, img_b_bgr = to_bgr(img_a), to_bgr(img_b)

        cv2.imwrite(os.path.join(cd_dir, name), out.change_map.astype(np.uint8) * 255)
        save_sam_results(img_a_bgr, out.nodes_a, args.prompts, name, "A", sam_dir)
        save_sam_results(img_b_bgr, out.nodes_b, args.prompts, name, "B", sam_dir)
        save_rejected(img_a_bgr, out.rejected_a, name, cand_dir)
        save_rejected(img_b_bgr, out.rejected_b, name, cand_dir)
        save_important_results(img_a_bgr, img_b_bgr, out, name, important_dir)

        if evaluator is not None:
            gt = sample[2] if binary else (sample[2] != sample[3]).astype(np.uint8)
            evaluator.add_batch(gt.astype(int), out.change_map.astype(int))

    extra = {"num_pairs": len(dataset), "stats": totals}
    if evaluator is not None:
        Pixel_evaluation(evaluator, os.path.join(cd_dir, f"{args.mode}_EvaResults.txt"), PixelEva=True)
        extra["metrics"] = binary_metrics(evaluator)
    save_run_config(args, args.output_dir, extra)
    print(f"\n[visualize_cd] 完成\n  CD         -> {cd_dir}\n  SAM masks  -> {sam_dir}\n  Candidates -> {cand_dir}\n  Matches    -> {important_dir}")


if __name__ == "__main__":
    from run_graph_cd import parse_args

    run_visualization(parse_args())
