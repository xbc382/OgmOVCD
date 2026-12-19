"""
summarize_decompose.py —— 把 decompose_errors.py 的输出整理成主表 / 分层表 / 孤立性表

用法：
  python summarize_decompose.py result/decompose LEVIR WHU
"""
from __future__ import annotations

import argparse
import csv
import os

CATS = ["① 基础模型未检出", "② 候选优化剔除", "③a 改扩建/局部拆除",
        "③b 其他匹配为未变化", "④ 结构校验恢复", "⑤ 正确检出"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("datasets", nargs="+")
    args = ap.parse_args()

    px, ins, strata, iso = {}, {}, {}, {}
    for d in args.datasets:
        base = os.path.join(args.root, d)
        px[d] = {r["category"]: r for r in load(os.path.join(base, "fate_pixels.csv"))}
        ins[d] = {r["category"]: r for r in load(os.path.join(base, "fate_instances.csv"))}
        strata[d] = load(os.path.join(base, "strata.csv"))
        iso[d] = load(os.path.join(base, "isolation.csv"))

    head = "| 去向 | " + " | ".join(
        f"{d} 像素 | 占比 | 实例 | 实例占比" for d in args.datasets) + " |"
    print(head)
    print("|---|" + "---|---|---|---|" * len(args.datasets))
    for c in CATS:
        cells = []
        for d in args.datasets:
            p = px[d].get(c, {"pixels": "0", "share": "0"})
            i = ins[d].get(c, {"instances": "0", "share": "0"})
            cells.append(f"{int(p['pixels']):,} | {float(p['share']):.4f} | "
                         f"{int(i['instances'])} | {float(i['share']):.4f}")
        print(f"| {c} | " + " | ".join(cells) + " |")
    cells = []
    for d in args.datasets:
        p = px[d].get("合计", {"pixels": "0", "share": "0"})
        i = ins[d].get("合计", {"instances": "0", "share": "0"})
        cells.append(f"{int(p['pixels']):,} | {float(p['share']):.4f} | "
                     f"{int(i['instances'])} | {float(i['share']):.4f}")
    print("| 合计 | " + " | ".join(cells) + " |")

    print("\n### 密集度分层\n")
    print("| 数据集 | 层 | 影像对 | IoU | F1 | ③a+③b 占比 |")
    print("|---|---|---|---|---|---|")
    for d in args.datasets:
        for r in strata[d]:
            print(f"| {d} | {r['stratum']} | {r['pairs']} | {float(r['IoU']):.4f} | "
                  f"{float(r['F1']):.4f} | {float(r['matched_share']):.4f} |")

    print("\n### 孤立性分组（实例召回，阈值 50%）\n")
    print("| 数据集 | 运行 | 分组 | 实例数 | 召回数 | 召回率 |")
    print("|---|---|---|---|---|---|")
    for d in args.datasets:
        for r in iso[d]:
            print(f"| {d} | {'完整' if r['graph'] == 'on' else '关结构校验'} | "
                  f"{r['group']} | {r['instances']} | {r['recalled']} | {float(r['recall']):.4f} |")


if __name__ == "__main__":
    main()
