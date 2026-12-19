"""
decompose_errors.py —— 真值变化像素的最终去向分解（只记录，不改判定）

按互斥顺序给每个真值变化像素归类：
  ① 基础模型未检出     该像素不在任一时相的原始候选掩码内
  ② 候选优化剔除       覆盖它的候选在去重 / DBSCAN 中被删除（且没有保留的候选覆盖它）
  ③a 改扩建 / 局部拆除 初始匹配成功，且该匹配对按平均位移对齐后的差异区域与真值重叠 ≥ 50%
  ③b 其他匹配为未变化 初始匹配成功，但不属于 ③a
  ④ 结构校验恢复       初始判变化，被 relax / cover / noise 改判为未变化
  ⑤ 正确检出           最终保留为变化

同时输出：候选删除记录（含删除原因与掩码）、结构校验改判事件、密集度分层、
孤立性分组下的实例召回（可对照“关结构校验”），以及误检侧拆分。

用法：
  python decompose_errors.py --datasets LEVIR WHU
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace

import numpy as np
from scipy import ndimage

from core import change_map_from_result, match_nodes
from graph_check import build_adjacency, graph_structure_check
from pipeline import GraphCDPipeline, relax_similarity_floor
from run_graph_cd import (
    add_candidate_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args,
    candidate_config_from_args, graph_config_from_args, match_config_from_args,
)
from second_binary import ChangeDetectionPairDataset

DATASETS = {
    "LEVIR": dict(root="/root/autodl-tmp/LEVIR-CD", conf=0.60,
                  cache="./cache_conf_LEVIR_test/c0.60", prompts=["building", "buildings", "house"]),
    "WHU": dict(root="/root/autodl-tmp/WHU_CD", conf=0.30,
                cache="./cache_conf_WHU_test/c0.30", prompts=["building", "buildings", "house"]),
}
CAT_NAMES = {1: "① 基础模型未检出", 2: "② 候选优化剔除", 3: "③a 改扩建/局部拆除",
             4: "③b 其他匹配为未变化", 5: "④ 结构校验恢复", 6: "⑤ 正确检出"}
# 内部编号：1 未检出，2 剔除，3 匹配(待拆 3a/3b)，4 结构校验恢复，5 正确检出
# 输出时把 3 拆成 3a / 3b（3a=3，3b=6 的内部槽位见 assign_categories）


def union_masks(nodes, shape) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    for n in nodes:
        m |= n.mask.astype(bool)
    return m


def translate(mask: np.ndarray, dy: float, dx: float) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    dy, dx = int(round(dy)), int(round(dx))
    ys0, ys1 = max(0, dy), min(h, h + dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    if ys0 >= ys1 or xs0 >= xs1:
        return out
    out[ys0:ys1, xs0:xs1] = mask[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def assign_categories(gt, raw_any, kept_any, rej_any, matched_any, restored_any, match_diff):
    """返回 0..5 的类别图（0 = 非真值像素）；3=③a，4=③b，5=④，6=⑤，1=①，2=②。"""
    cat = np.zeros(gt.shape, dtype=np.uint8)
    cat[gt & ~raw_any] = 1
    cat[gt & (cat == 0) & rej_any & ~kept_any] = 2
    cat[gt & (cat == 0) & matched_any] = 3
    cat[gt & (cat == 3) & match_diff] = 3      # 3a 槽位
    cat[gt & (cat == 3) & ~match_diff] = 4     # 3b 槽位
    cat[gt & (cat == 0) & restored_any] = 5
    cat[gt & (cat == 0)] = 6
    return cat


def instance_isolation(gt: np.ndarray, radius: int = 10):
    """把真值变化实例分为孤立 / 非孤立：膨胀 radius 像素后是否触及其它实例。"""
    lab, n = ndimage.label(gt, structure=np.ones((3, 3), dtype=int))
    isolated = np.zeros(n + 1, dtype=bool)
    if n == 0:
        return lab, n, isolated
    objs = ndimage.find_objects(lab)
    for k, sl in enumerate(objs, start=1):
        if sl is None:
            isolated[k] = True
            continue
        y0, y1 = max(0, sl[0].start - radius), min(gt.shape[0], sl[0].stop + radius)
        x0, x1 = max(0, sl[1].start - radius), min(gt.shape[1], sl[1].stop + radius)
        comp = lab[y0:y1, x0:x1] == k
        near = ndimage.binary_dilation(comp, iterations=radius) & (lab[y0:y1, x0:x1] > 0) & \
               (lab[y0:y1, x0:x1] != k)
        isolated[k] = not bool(near.any())
    return lab, n, isolated


def main() -> None:
    ap = argparse.ArgumentParser()
    add_sam3_args(ap)
    add_candidate_args(ap)
    add_matching_args(ap)
    add_graph_args(ap)
    add_flow_args(ap, with_visualize=False)
    ap.add_argument("--datasets", nargs="+", default=["LEVIR", "WHU"], choices=list(DATASETS))
    ap.add_argument("--isolation-radius", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.set_defaults(output_dir="./result/decompose")
    args = ap.parse_args()

    cand_cfg = candidate_config_from_args(args)
    match_cfg = match_config_from_args(args)
    graph_cfg = graph_config_from_args(args)

    for ds_name in args.datasets:
        spec = DATASETS[ds_name]
        out_dir = os.path.join(args.output_dir, ds_name)
        os.makedirs(out_dir, exist_ok=True)

        ds = ChangeDetectionPairDataset(spec["root"], mode="test", return_binary=True,
                                        limit=args.limit)
        pipeline = GraphCDPipeline(
            sam3_checkpoint=args.sam3_ckpt, prompts=spec["prompts"],
            match_cfg=match_cfg, candidate_cfg=cand_cfg, graph_cfg=graph_cfg,
            device=args.device, resolution=args.resolution,
            window_size=args.window_size, window_stride=args.window_stride,
            merge_iou=args.merge_iou, merge_containment=args.merge_containment,
            merge_prompts=args.merge_prompts,
            confidence_threshold=spec["conf"], feature_key=args.feature_key,
            flow="aggregated", cache_dir=spec["cache"],
        )
        print(f"\n[{ds_name}] {len(ds)} 对，conf={spec['conf']}", flush=True)

        px_counts = np.zeros(7, dtype=np.int64)      # 内部槽位 1..6
        inst_counts = np.zeros(7, dtype=np.int64)
        strata = {}                                   # 层 -> [tp, fp, fn, matched_px, gt_px]
        iso_stats = {"on": {"iso": [0, 0], "non": [0, 0]}, "off": {"iso": [0, 0], "non": [0, 0]}}
        events, rejects_gt, fp_split = [], [], []
        total_gt = 0
        candidates_per_pair = []
        mismatch = 0
        identical = True

        for idx in range(len(ds)):
            name = ds.get_mask_name(idx)
            img_a, img_b, gt = ds[idx]
            gt = np.asarray(gt).astype(bool)
            shape = img_a.shape[:2]

            raw_na, raw_nb = pipeline.get_raw_nodes(img_a, img_b, name)
            groups, cand_out = pipeline.prepare(raw_na, raw_nb, shape, cand_cfg)
            _, na, nb = groups[0]

            res0 = match_nodes(na, nb, shape, match_cfg)
            adj_a = build_adjacency(na, graph_cfg) if graph_cfg.enabled_steps else []
            adj_b = build_adjacency(nb, graph_cfg) if graph_cfg.enabled_steps else []

            # 关结构校验的变化图
            change_off = change_map_from_result(na, nb, res0, shape)
            res1, info = (graph_structure_check(
                na, nb, res0, shape, graph_cfg,
                match_threshold=match_cfg.match_threshold,
                similarity_floor=relax_similarity_floor(match_cfg),
                adj_a=adj_a, adj_b=adj_b,
            ) if graph_cfg.enabled_steps else (res0, {"stats": {}}))
            change_on = change_map_from_result(na, nb, res1, shape)

            # 与主流程逐位一致性校验（同一批缓存与配置）
            prod = pipeline.match_prepared(groups, shape, match_cfg, graph_cfg, cand_out.stats)
            if not np.array_equal(prod.change_map.astype(bool), change_on):
                identical = False

            raw_any = union_masks(list(raw_na) + list(raw_nb), shape)
            kept_any = union_masks(list(na) + list(nb), shape)
            rej_any = union_masks(cand_out.rejected_a + cand_out.rejected_b, shape)

            matched_any = np.zeros(shape, dtype=bool)
            for n, ok in zip(na, res0.matched_a):
                if ok:
                    matched_any |= n.mask.astype(bool)
            for n, ok in zip(nb, res0.matched_b):
                if ok:
                    matched_any |= n.mask.astype(bool)

            restored_any = np.zeros(shape, dtype=bool)
            for nodes, s0, s1 in ((na, res0.state_a, res1.state_a), (nb, res0.state_b, res1.state_b)):
                for n, a0, a1 in zip(nodes, s0, s1):
                    if str(a0) == "changed" and str(a1) != "changed":
                        restored_any |= n.mask.astype(bool)

            # ③a：初始匹配对按平均位移对齐后的差异区域（差异 ≥50% 落在真值上才计入）
            match_diff = np.zeros(shape, dtype=bool)
            for i, j in res0.pairs:
                dy = nb[j].centroid[1] - na[i].centroid[1]
                dx = nb[j].centroid[0] - na[i].centroid[0]
                diff = translate(na[i].mask.astype(bool), dy, dx) ^ nb[j].mask.astype(bool)
                n_diff = int(diff.sum())
                if n_diff and int((diff & gt).sum()) / n_diff >= 0.5:
                    match_diff |= diff

            cat = assign_categories(gt, raw_any, kept_any, rej_any, matched_any, restored_any, match_diff)
            total_gt += int(gt.sum())
            for c in range(1, 7):
                px_counts[c] += int(np.count_nonzero(cat == c))

            # 实例归属与召回
            lab, n_inst, isolated = instance_isolation(gt, args.isolation_radius)
            if n_inst:
                for k in range(1, n_inst + 1):
                    comp = lab == k
                    area = int(comp.sum())
                    if area == 0:
                        continue
                    cov_on = int((comp & change_on).sum()) / area
                    cov_off = int((comp & change_off).sum()) / area
                    # 实例口径（写死）：被最终变化图覆盖 ≥50% 记为 ⑤ 正确检出；
                    # 否则按其未检出像素（①–④）的多数类别归属，保证同一实例只计入一类
                    if cov_on >= 0.5:
                        major = 6
                    else:
                        miss = cat[comp]
                        miss = miss[(miss >= 1) & (miss <= 5)]
                        vals, cnts = np.unique(miss, return_counts=True)
                        major = int(vals[np.argmax(cnts)]) if vals.size else 6
                    inst_counts[major] += 1
                    group = "iso" if isolated[k] else "non"
                    iso_stats["on"][group][0] += int(cov_on >= 0.5)
                    iso_stats["on"][group][1] += 1
                    iso_stats["off"][group][0] += int(cov_off >= 0.5)
                    iso_stats["off"][group][1] += 1

            # 结构校验改判事件
            for side, nodes, s0, s1 in (("A", na, res0.state_a, res1.state_a),
                                        ("B", nb, res0.state_b, res1.state_b)):
                for k, (a0, a1) in enumerate(zip(s0, s1)):
                    if str(a0) != str(a1):
                        events.append({"pair": name, "side": side, "node": k,
                                       "area": int(nodes[k].area),
                                       "from": str(a0), "to": str(a1)})

            # 被删且与真值有重叠的候选（误删嫌疑）
            for side, nodes in (("A", cand_out.rejected_a), ("B", cand_out.rejected_b)):
                for n in nodes:
                    ov = int((n.mask.astype(bool) & gt).sum())
                    if ov > 0:
                        rejects_gt.append({"pair": name, "side": side,
                                           "reason": getattr(n, "reject_reason", "?"),
                                           "area": int(n.area), "gt_overlap": ov,
                                           "score": round(float(n.score), 4)})

            # 逐对统计��密集度分层 + IoU/F1
            tp = int((change_on & gt).sum())
            fp = int((change_on & ~gt).sum())
            fn = int((~change_on & gt).sum())
            candidates_per_pair.append((len(raw_na) + len(raw_nb), tp, fp, fn,
                                        int(np.count_nonzero((cat == 3) | (cat == 4))), int(gt.sum())))

            # 误检侧拆分
            fp_px = change_on & ~gt
            fp_mismatch = fp_px & matched_any
            outlier_masks = np.zeros(shape, dtype=bool)
            for n, ok in zip(na, res0.matched_a):
                if getattr(n, "outlier", False):
                    outlier_masks |= n.mask.astype(bool)
            for n, ok in zip(nb, res0.matched_b):
                if getattr(n, "outlier", False):
                    outlier_masks |= n.mask.astype(bool)
            fp_out = fp_px & ~fp_mismatch & outlier_masks
            fp_iso = fp_px & ~fp_mismatch & ~fp_out
            fp_split.append({"pair": name, "fp": int(fp_px.sum()), "mismatch": int(fp_mismatch.sum()),
                             "outlier": int(fp_out.sum()), "isolated": int(fp_iso.sum())})
            mismatch += int(fp_mismatch.sum())

            if (idx + 1) % 100 == 0:
                print(f"  {idx + 1}/{len(ds)}", flush=True)

        # 汇总输出
        with open(os.path.join(out_dir, "fate_pixels.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["category", "pixels", "share"])
            for c in range(1, 7):
                w.writerow([CAT_NAMES[c], int(px_counts[c]),
                            round(px_counts[c] / max(1, total_gt), 6)])
            w.writerow(["合计", int(px_counts[1:].sum()), round(px_counts[1:].sum() / max(1, total_gt), 6)])

        with open(os.path.join(out_dir, "fate_instances.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["category", "instances", "share"])
            tot = int(inst_counts[1:].sum())
            for c in range(1, 7):
                w.writerow([CAT_NAMES[c], int(inst_counts[c]), round(inst_counts[c] / max(1, tot), 6)])
            w.writerow(["合计", tot, 1.0 if tot else 0.0])

        with open(os.path.join(out_dir, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pair", "candidates", "tp", "fp", "fn", "matched_px", "gt_px"])
            for idx, row in enumerate(candidates_per_pair):
                w.writerow([ds.get_mask_name(idx), *row])

        with open(os.path.join(out_dir, "strata.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["stratum", "pairs", "IoU", "F1", "matched_share", "empty_gt_pairs"])
            valid = [r for r in candidates_per_pair if r[5] > 0]   # 空真值对不参与分层与 IoU
            n_empty = len(candidates_per_pair) - len(valid)
            print(f"[{ds_name}] 空真值对 {n_empty}/{len(candidates_per_pair)}，已排除出分层统计", flush=True)
            if valid:
                counts = np.array([c[0] for c in valid])
                q1, q2 = np.quantile(counts, [1 / 3, 2 / 3])
                buckets = {"sparse": [], "medium": [], "dense": []}
                for row in valid:
                    key = "sparse" if row[0] <= q1 else ("medium" if row[0] <= q2 else "dense")
                    buckets[key].append(row)
                for key in ("sparse", "medium", "dense"):
                    rs = buckets[key]
                    tp = sum(r[1] for r in rs)
                    fp = sum(r[2] for r in rs)
                    fn = sum(r[3] for r in rs)
                    gtp = sum(r[5] for r in rs)
                    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
                    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                    share = sum(r[4] for r in rs) / gtp if gtp else 0.0
                    w.writerow([key, len(rs), round(iou, 6), round(f1, 6), round(share, 6), n_empty])

        with open(os.path.join(out_dir, "isolation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["graph", "group", "instances", "recalled", "recall"])
            for g in ("on", "off"):
                for group, label in (("iso", "isolated"), ("non", "non-isolated")):
                    hit, tot = iso_stats[g][group]
                    w.writerow([g, label, tot, hit, round(hit / tot, 6) if tot else 0.0])

        with open(os.path.join(out_dir, "graph_events.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["pair", "side", "node", "area", "from", "to"])
            w.writeheader()
            w.writerows(events)

        with open(os.path.join(out_dir, "rejected_gt_overlap.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["pair", "side", "reason", "area", "gt_overlap", "score"])
            w.writeheader()
            w.writerows(rejects_gt)

        with open(os.path.join(out_dir, "fp_split.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["pair", "fp", "mismatch", "outlier", "isolated"])
            w.writeheader()
            w.writerows(fp_split)

        print(f"[{ds_name}] 真值像素 {total_gt}；互斥校验 "
              f"{'通过' if int(px_counts[1:].sum()) == total_gt else '失败'}", flush=True)
        print(f"[{ds_name}] 与主流程变化图逐位一致: {identical}", flush=True)
        print(f"[{ds_name}] 实例数 {int(inst_counts[1:].sum())}；改判事件 {len(events)}；"
              f"与真值重叠的被删候选 {len(rejects_gt)}", flush=True)
        for c in range(1, 7):
            print(f"    {CAT_NAMES[c]:22s} px={int(px_counts[c]):>10d} "
                  f"({px_counts[c] / max(1, total_gt):.4f})  inst={int(inst_counts[c])}", flush=True)


if __name__ == "__main__":
    main()
