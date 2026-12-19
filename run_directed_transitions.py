"""
run_directed_transitions.py —— SECOND 上有方向、带类别的变化转换评估

思路
----
逐类运行完整方法（滑窗 + 3 同义词 + 全部模块），取每一类在两期的
“未匹配/判为变化”节点掩码：
    dis_A[c]  = 前一期中被判为消失的 c 类对象掩码并集
    app_B[c]  = 后一期中被判为新增的 c 类对象掩码并集
背景视为“未被任何类覆盖的区域”，故
    dis_A[背景] = 全图 − 前一期所有对象掩码并集，app_B[背景] 同理。

对每个转换 (A, B)（A≠B）比较三种预测：
    双侧  : dis_A[A] ∩ app_B[B]
    单侧A : dis_A[A]
    单侧B : app_B[B]

真值：label1 中为 A 且 label2 中为 B 的像素。

输出
----
  transitions.csv   每个 (A,B) 的真值像素、实例数、三种变体的 IoU/F1
  instances.csv     每个真值转换实例的像素数、被 A/B/双侧覆盖的比例与命中标记
  per_class.csv     各类“消失∪新增”逐类二值评估（与表 3 对照）
  matrix_two.csv    7×7 转换矩阵（格内为双侧 IoU）

用法
----
  python run_directed_transitions.py --mode test \
      --sam3-ckpt ./sam3/model/sam3.pt --window-size 512 --window-stride 384 \
      --output-dir ./result/directed_SECOND
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from scipy import ndimage

from second_binary import CLASSES, ChangeDetectionPairDataset
from pipeline import GraphCDPipeline
from run_graph_cd import (
    add_candidate_args, add_data_args, add_flow_args, add_graph_args, add_matching_args, add_sam3_args,
    candidate_config_from_args, graph_config_from_args, match_config_from_args,
)

# 类别 -> (三个同义词提示词, 最优置信度, 缓存子目录, 语义索引)
CLASS_SPEC = {
    "water":          (["water", "lake", "river"],                0.40, "cache_conf_SECOND_water/c0.40",          1),
    "surface":        (["ground", "bare soil", "pavement"],       0.40, "cache_conf_SECOND_surface/c0.40",        2),
    "low_vegetation": (["grass", "low vegetation", "shrub"],      0.30, "cache_conf_SECOND_low_vegetation/c0.30", 3),
    "tree":           (["tree", "trees", "forest"],               0.30, "cache_conf_SECOND_tree/c0.30",           4),
    "building":       (["building", "buildings", "house"],        0.50, "cache_conf_SECOND_building/c0.50",       5),
    "play_ground":    (["playground", "sports field", "track"],   0.80, "cache_conf_SECOND_play_ground/c0.80",    6),
}
SHORT = {0: "background", 1: "water", 2: "surface", 3: "low_vegetation",
         4: "tree", 5: "building", 6: "play_ground"}


def union_masks(nodes, flags, shape) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    for n, f in zip(nodes, flags):
        if f:
            m |= n.mask.astype(bool)
    return m


def add_counts(acc: dict, pred: np.ndarray, gt: np.ndarray) -> None:
    acc["tp"] += int(np.count_nonzero(pred & gt))
    acc["fp"] += int(np.count_nonzero(pred & ~gt))
    acc["fn"] += int(np.count_nonzero(~pred & gt))


def metrics(acc: dict) -> dict:
    tp, fp, fn = acc["tp"], acc["fp"], acc["fn"]
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {"IoU": iou, "F1": f1, "Precision": p, "Recall": r}


def main() -> None:
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    add_sam3_args(ap)
    add_candidate_args(ap)
    add_matching_args(ap)
    add_graph_args(ap)
    add_flow_args(ap, with_visualize=False)
    ap.add_argument("--hit-ratio", type=float, default=0.5, help="实例被掩码覆盖多少比例算命中")
    ap.set_defaults(output_dir="./result/directed_SECOND")
    args = ap.parse_args()

    h, w = 0, 0
    ds = ChangeDetectionPairDataset(args.data_root, mode=args.mode, return_semantic=True,
                                    list_file=args.list_file, limit=args.limit)
    print(f"[数据] SECOND/{args.mode}  {len(ds)} 对（语义标签）", flush=True)

    cand = candidate_config_from_args(args)
    match = match_config_from_args(args)
    graph = graph_config_from_args(args)

    pipes = {}
    for name, (prompts, conf, cache, _) in CLASS_SPEC.items():
        pipes[name] = GraphCDPipeline(
            sam3_checkpoint=args.sam3_ckpt, prompts=prompts,
            match_cfg=match, candidate_cfg=cand, graph_cfg=graph,
            device=args.device, resolution=args.resolution,
            window_size=args.window_size, window_stride=args.window_stride,
            merge_iou=args.merge_iou, merge_containment=args.merge_containment,
            merge_prompts=args.merge_prompts,
            confidence_threshold=conf, feature_key=args.feature_key,
            flow="aggregated", cache_dir=cache,
        )
    print("[流水线] 六类缓存已挂载（命中缓存时不加载 SAM 3）", flush=True)

    n_cls = len(SHORT)
    trans = {f"{a}->{b}": {"a": a, "b": b, "gt": 0, "inst": 0,
                           "two": {"tp": 0, "fp": 0, "fn": 0},
                           "oneA": {"tp": 0, "fp": 0, "fn": 0},
                           "oneB": {"tp": 0, "fp": 0, "fn": 0}}
             for a in range(n_cls) for b in range(n_cls) if a != b}
    per_cls = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in range(1, n_cls)}
    hit = {"both": 0, "onlyA": 0, "onlyB": 0, "neither": 0}
    inst_rows = []

    for idx in range(len(ds)):
        name = ds.get_mask_name(idx)
        img_a, img_b, sem_a, sem_b = ds[idx]
        sem_a = sem_a.astype(np.uint8)
        sem_b = sem_b.astype(np.uint8)
        shape = img_a.shape[:2]

        dis, app = {}, {}
        all_a = np.zeros(shape, dtype=bool)
        all_b = np.zeros(shape, dtype=bool)
        for cname, (_, _, _, cidx) in CLASS_SPEC.items():
            pipe = pipes[cname]
            na, nb = pipe.get_raw_nodes(img_a, img_b, name)
            groups, cinfo = pipe.prepare(na, nb, shape, cand)
            out = pipe.match_prepared(groups, shape, match, graph, cinfo.stats)
            res = out.result
            dis[cidx] = union_masks(out.nodes_a, res.changed_a, shape)
            app[cidx] = union_masks(out.nodes_b, res.changed_b, shape)
            for n in out.nodes_a:
                all_a |= n.mask.astype(bool)
            for n in out.nodes_b:
                all_b |= n.mask.astype(bool)
            # 逐类二值评估：消失∪新增 vs 该类 XOR 真值
            gt_c = (sem_a == cidx) ^ (sem_b == cidx)
            pred_c = dis[cidx] | app[cidx]
            add_counts(per_cls[cidx], pred_c, gt_c)
            per_cls[cidx]["gt"] += int(np.count_nonzero(gt_c))
            del na, nb, groups, cinfo, out, pred_c, gt_c
        dis[0] = ~all_a
        app[0] = ~all_b

        for key, t in trans.items():
            a, b = t["a"], t["b"]
            gt = (sem_a == a) & (sem_b == b)
            n_px = int(np.count_nonzero(gt))
            if n_px == 0:
                continue
            t["gt"] += n_px
            two = dis[a] & app[b]
            add_counts(t["two"], two, gt)
            add_counts(t["oneA"], dis[a], gt)
            add_counts(t["oneB"], app[b], gt)

            lab, n_inst = ndimage.label(gt, structure=np.ones((3, 3), dtype=int))
            if n_inst == 0:
                continue
            t["inst"] += int(n_inst)
            objs = ndimage.find_objects(lab)
            for k, sl in enumerate(objs, start=1):
                if sl is None:
                    continue
                comp = lab[sl] == k
                area = int(np.count_nonzero(comp))
                if area == 0:
                    continue
                ca = int(np.count_nonzero(comp & dis[a][sl])) / area
                cb = int(np.count_nonzero(comp & app[b][sl])) / area
                ct = int(np.count_nonzero(comp & two[sl])) / area
                ha, hb = ca >= args.hit_ratio, cb >= args.hit_ratio
                tag = "both" if (ha and hb) else ("onlyA" if ha else ("onlyB" if hb else "neither"))
                hit[tag] += 1
                inst_rows.append({"pair": name, "instance": k, "A": SHORT[a], "B": SHORT[b],
                                  "area": area, "cov_A": round(ca, 4), "cov_B": round(cb, 4),
                                  "cov_two": round(ct, 4), "hit": tag})
        if (idx + 1) % 50 == 0:
            print(f"  {idx + 1}/{len(ds)}", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "transitions.csv"), "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        cols = ["A", "B", "gt_px", "gt_instances"]
        for v in ("two", "oneA", "oneB"):
            cols += [f"IoU_{v}", f"F1_{v}", f"P_{v}", f"R_{v}", f"tp_{v}", f"fp_{v}", f"fn_{v}"]
        wcsv.writerow(cols)
        for key, t in trans.items():
            row = [SHORT[t["a"]], SHORT[t["b"]], t["gt"], t["inst"]]
            for v in ("two", "oneA", "oneB"):
                m = metrics(t[v])
                row += [round(m[k], 6) for k in ("IoU", "F1", "Precision", "Recall")]
                row += [t[v]["tp"], t[v]["fp"], t[v]["fn"]]
            wcsv.writerow(row)

    with open(os.path.join(args.output_dir, "instances.csv"), "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=["pair", "instance", "A", "B", "area",
                                             "cov_A", "cov_B", "cov_two", "hit"])
        wcsv.writeheader()
        wcsv.writerows(inst_rows)

    with open(os.path.join(args.output_dir, "per_class.csv"), "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["class", "gt_px", "IoU", "F1", "Precision", "Recall", "tp", "fp", "fn"])
        for c in range(1, n_cls):
            m = metrics(per_cls[c])
            wcsv.writerow([SHORT[c], per_cls[c]["gt"], *[round(m[k], 6) for k in ("IoU", "F1", "Precision", "Recall")],
                           per_cls[c]["tp"], per_cls[c]["fp"], per_cls[c]["fn"]])

    with open(os.path.join(args.output_dir, "matrix_two.csv"), "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["A\\B"] + [SHORT[b] for b in range(n_cls)])
        for a in range(n_cls):
            row = [SHORT[a]]
            for b in range(n_cls):
                if a == b:
                    row.append("")
                else:
                    m = metrics(trans[f"{a}->{b}"]["two"])
                    row.append(round(m["IoU"], 4) if trans[f"{a}->{b}"]["gt"] else "")
            wcsv.writerow(row)

    total_inst = sum(hit.values())
    print(f"\n[实例命中] 共 {total_inst} 个真值转换实例: {hit}", flush=True)
    print(f"[输出] {args.output_dir}/transitions.csv, instances.csv, per_class.csv, matrix_two.csv", flush=True)


if __name__ == "__main__":
    main()
