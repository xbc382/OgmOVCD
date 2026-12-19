"""
summarize_win512.py —— 汇总 512 滑窗配置下的 OAT 扫描（可处理按模块拆分的多个 CSV）

用法：
  python summarize_win512.py result/sweep_win512_WHU/param_sweep.csv \
      result/sweep_win512_LEVIR_candidate/param_sweep.csv ...
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--min-delta", type=float, default=0.001)
    ap.add_argument("--json-out", default=None,
                    help="写出 apply_best.py 可读的 summary JSON（baseline_IoU + best）")
    args = ap.parse_args()

    rows = []
    for p in args.csv:
        rows.extend(load(p))
    base = max((float(r["IoU"]) for r in rows if r["param"] == "(default)"), default=0.0)

    groups = defaultdict(list)
    for r in rows:
        if r["param"] == "(default)":
            continue
        groups[f"{r['module']}.{r['param']}"].append(r)

    print(f"基准 IoU = {base:.4f}   （参数组 {len(groups)}）\n")
    print(f"{'参数':38s} {'默认':>10s} {'最优':>10s} {'最优IoU':>8s} {'Δ':>8s}")
    out = []
    for key, rs in groups.items():
        b = max(rs, key=lambda r: float(r["IoU"]))
        # 默认取值：与 (default) 行同 IoU 的那个取值
        d = min(rs, key=lambda r: abs(float(r["IoU"]) - base))
        out.append((float(b["IoU"]) - base, key, d["value"], b["value"], float(b["IoU"]), len(rs)))
    for delta, key, dv, bv, biou, n in sorted(out, reverse=True):
        if abs(delta) < args.min_delta:
            continue
        print(f"{key:38s} {dv:>10s} {bv:>10s} {biou:8.4f} {delta:+8.4f}  ({n} 取值)")
    flat = [o for o in out if abs(o[0]) < args.min_delta]
    print(f"\n其余 {len(flat)} 个参数 |Δ| < {args.min_delta}")

    if args.json_out:
        best = {}
        for key, rs in groups.items():
            b = max(rs, key=lambda r: float(r["IoU"]))
            best[key] = {"value": b["value"], "IoU": float(b["IoU"]), "F1": float(b["F1"])}
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"baseline_IoU": base, "best": best}, f, ensure_ascii=False, indent=2)
        print(f"[写入] {args.json_out}")


if __name__ == "__main__":
    main()
