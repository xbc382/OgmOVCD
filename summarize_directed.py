"""
summarize_directed.py —— 把 run_directed_transitions.py 的输出整理成论文用表

用法：
  python summarize_directed.py result/directed_SECOND
输出：主表（样本量过滤 + “其他”合并）、7×7 双侧 IoU 矩阵、命中率表、逐类二值对照。
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter

CLASSES = ["background", "water", "surface", "low_vegetation", "tree", "building", "play_ground"]
# 表 3 的逐类 IoU（置信度敏感性实验中各类最优，见 §7.5）
REF_PER_CLASS = {"water": 0.2171, "surface": 0.2463, "low_vegetation": 0.2371,
                 "tree": 0.1354, "building": 0.3375, "play_ground": 0.0838}


def f(x: str) -> float:
    return float(x) if x not in ("", None) else 0.0


def m_from(tp, fp, fn):
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return iou, f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--min-px", type=int, default=500)
    ap.add_argument("--min-inst", type=int, default=10)
    args = ap.parse_args()

    with open(os.path.join(args.dir, "transitions.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    main_rows, other_rows = [], []
    for r in rows:
        if int(r["gt_px"]) == 0:
            continue
        if int(r["gt_px"]) >= args.min_px or int(r["gt_instances"]) >= args.min_inst:
            main_rows.append(r)
        else:
            other_rows.append(r)
    main_rows.sort(key=lambda r: -int(r["gt_px"]))

    def agg(rs, pre):
        tp = sum(int(r[f"tp_{pre}"]) for r in rs)
        fp = sum(int(r[f"fp_{pre}"]) for r in rs)
        fn = sum(int(r[f"fn_{pre}"]) for r in rs)
        return m_from(tp, fp, fn)

    print("## 主表：有方向的类别转换（样本量过滤后）\n")
    print("| 转换类型 | 真值像素 | 真值实例 | 双侧 IoU | 单侧 IoU | 双侧 F1 | 单侧 F1 | 单侧B IoU |")
    print("|---|---|---|---|---|---|---|---|")
    for r in main_rows:
        i2, f2 = f(r["IoU_two"]), f(r["F1_two"])
        ia, fa = f(r["IoU_oneA"]), f(r["F1_oneA"])
        ib = f(r["IoU_oneB"])
        print(f"| {r['A']}→{r['B']} | {int(r['gt_px']):,} | {int(r['gt_instances'])} | "
              f"{i2:.4f} | {ia:.4f} | {f2:.4f} | {fa:.4f} | {ib:.4f} |")
    if other_rows:
        px = sum(int(r["gt_px"]) for r in other_rows)
        ins = sum(int(r["gt_instances"]) for r in other_rows)
        i2, f2 = agg(other_rows, "two")
        ia, fa = agg(other_rows, "oneA")
        ib, _ = agg(other_rows, "oneB")
        print(f"| 其他（{len(other_rows)} 类，合计） | {px:,} | {ins} | "
              f"{i2:.4f} | {ia:.4f} | {f2:.4f} | {fa:.4f} | {ib:.4f} |")

    # 7×7 双侧 IoU 矩阵
    print("\n## 7×7 转换矩阵（双侧 IoU）\n")
    print("| A \\ B | " + " | ".join(CLASSES) + " |")
    print("|---|" + "---|" * len(CLASSES))
    idx = {(r["A"], r["B"]): r for r in rows}
    for a in CLASSES:
        cells = []
        for b in CLASSES:
            if a == b:
                cells.append("—")
            else:
                r = idx.get((a, b))
                cells.append(f"{float(r['IoU_two']):.4f}" if r and int(r["gt_px"]) > 0 else "")
        print(f"| **{a}** | " + " | ".join(cells) + " |")

    # 命中率
    print("\n## 双侧命中率（实例覆盖 ≥ 50%）\n")
    with open(os.path.join(args.dir, "instances.csv"), encoding="utf-8") as fh:
        inst = list(csv.DictReader(fh))
    cnt = Counter(r["hit"] for r in inst)
    total = sum(cnt.values())
    print("| 命中方式 | 实例数 | 占真值转换实例比例 |")
    print("|---|---|---|")
    for key, name in (("both", "双侧同时命中"), ("onlyA", "仅 A 消失命中"),
                      ("onlyB", "仅 B 新增命中"), ("neither", "均未命中")):
        print(f"| {name} | {cnt.get(key, 0)} | {cnt.get(key, 0) / total:.4f} |" if total else
              f"| {name} | 0 | — |")
    print(f"| 合计 | {total} | 1.0000 |")

    # 逐类二值对照
    print("\n## 逐类二值评估（消失 ∪ 新增）与表 3 对照\n")
    print("| 类别 | 真值像素 | IoU | 表 3 IoU | Δ | F1 | Precision | Recall |")
    print("|---|---|---|---|---|---|---|---|")
    with open(os.path.join(args.dir, "per_class.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ref = REF_PER_CLASS.get(r["class"], 0.0)
            print(f"| {r['class']} | {int(r['gt_px']):,} | {f(r['IoU']):.4f} | {ref:.4f} | "
                  f"{f(r['IoU']) - ref:+.4f} | {f(r['F1']):.4f} | "
                  f"{f(r['Precision']):.4f} | {f(r['Recall']):.4f} |")


if __name__ == "__main__":
    main()
