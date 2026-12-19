"""
summarize_perturb.py —— 把扰动实验 CSV 整理成表，并画四种扰动的相对下降总览图

用法：
  python summarize_perturb.py result/perturb_LEVIR
输出：
  <dir>/perturb_table.md（Markdown 主表）
  <dir>/perturb_overview_drop.png（横轴扰动强度，纵轴完整方法 IoU 相对下降 %）
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["drop", "split", "merge", "erode"]
TITLES = {"drop": "删除（漏分割）", "split": "拆分（过分割）",
          "merge": "合并（欠分割）", "erode": "腐蚀（边界收缩）"}
TITLES_EN = {"drop": "Deletion (missed)", "split": "Splitting (over-seg.)",
             "merge": "Merging (under-seg.)", "erode": "Erosion (boundary)"}
def fmt_level(kind: str, level: float) -> str:
    return f"r={int(level)}px" if kind == "erode" else f"{level * 100:.0f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    args = ap.parse_args()
    path = os.path.join(args.dir, "perturb_results.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by = {(r["variant"], r["perturbation"], float(r["level"])): r for r in rows}
    kinds = [k for k in ORDER if any(r["perturbation"] == k for r in rows)]
    levels = {k: sorted({float(r["level"]) for r in rows if r["perturbation"] == k}) for k in kinds}

    lines = ["| 扰动 | 强度 | Baseline IoU | Baseline F1 | 完整 IoU | 完整 F1 | 相对下降 | "
             "去结构校验 IoU | 仅IoU IoU | 每对候选数 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in kinds:
        base0 = by.get(("full", k, levels[k][0]))
        for lv in levels[k]:
            b = by.get(("baseline", k, lv))
            f = by.get(("full", k, lv))
            n = by.get(("nograph", k, lv))
            i = by.get(("iou", k, lv))
            drop = (float(base0["IoU"]) - float(f["IoU"])) / float(base0["IoU"]) * 100 if base0 and f else 0.0
            lines.append(
                f"| {TITLES[k]} | {fmt_level(k, lv)} | "
                f"{float(b['IoU']):.4f} | {float(b['F1']):.4f} | {float(f['IoU']):.4f} | "
                f"{float(f['F1']):.4f} | {drop:.2f}% | {float(n['IoU']):.4f} | "
                f"{float(i['IoU']):.4f} | {float(f['cands_per_pair']):.1f} |")
    text = "\n".join(lines)
    with open(os.path.join(args.dir, "perturb_table.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)

    # 相对下降总览
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k in kinds:
        base0 = float(by[("full", k, levels[k][0])]["IoU"])
        xs = list(range(len(levels[k])))
        ys = [(base0 - float(by[("full", k, lv)]["IoU"])) / base0 * 100 for lv in levels[k]]
        ax.plot(xs, ys, marker="o", label=TITLES_EN[k])
        ax.set_xticks(xs)
    ax.set_xlabel("Perturbation strength (level 1-4)")
    ax.set_ylabel("IoU drop vs. clean (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, "perturb_overview_drop.png"), dpi=160)
    print(f"[写入] {os.path.join(args.dir, 'perturb_overview_drop.png')}")


if __name__ == "__main__":
    main()
