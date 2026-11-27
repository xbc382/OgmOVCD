"""
plot_utils.py —— 论文图的统一样式（matplotlib，输出静态 PNG，供 run_weight_sensitivity.py /
run_shift_robustness.py 使用）。

配色规则
  - 分类色（区分方法 / 曲线）按固定顺序取用：蓝、橙、青绿、黄、品红、绿、紫、红；
    前 3 色两两之间、前 5 色相邻两色之间均通过色觉缺陷区分度校验，不要打乱顺序或循环使用。
    青绿 / 黄 / 品红与白底对比度低于 3:1，因此每条曲线同时使用不同标记形状，
    并配图例；曲线数 ≤ 4 时在线尾直接标注；全部数值另存 CSV。
  - 顺序色阶（数值大小，如三元热力图）为单一蓝色由浅到深。
  - 线宽 2、标记 ≥ 8 px，网格与坐标轴弱化；文字一律用中性墨色，不用曲线颜色。
图中文字用英文（服务器通常没有中文字体）。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"
MISSING = "#f0efec"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def save(fig, path: str) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _spread_labels(ys: Sequence[float], min_gap: float) -> List[float]:
    """把直接标注的纵坐标（轴坐标 0–1）拉开到至少 min_gap，保持原有上下顺序。"""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        prev, cur = order[k - 1], order[k]
        if out[cur] - out[prev] < min_gap:
            out[cur] = out[prev] + min_gap
    return list(out)


def line_chart(
    ax,
    series: Sequence[Dict],
    xlabel: str,
    ylabel: str,
    title: Optional[str] = None,
    legend_title: Optional[str] = None,
    marks: Optional[Sequence[Dict]] = None,
) -> None:
    """折线图。series: [{"label", "x", "y"}]，按顺序取分类色与标记。
    marks: [{"x", "y", "series": k}]，在对应曲线上画空心大圆圈（如默认参数位置）。"""
    style_axes(ax)
    ends = []
    for k, s in enumerate(series):
        x = np.asarray(s["x"], dtype=float)
        y = np.asarray(s["y"], dtype=float)
        color = SERIES[k % len(SERIES)]
        ax.plot(x, y, color=color, linewidth=2.0, marker=MARKERS[k % len(MARKERS)], markersize=6.5,
                markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.0, label=s["label"],
                zorder=3)
        ok = np.isfinite(y)
        if ok.any():
            ends.append((k, x[ok][-1], y[ok][-1], s.get("short", s["label"])))
    for mk in marks or []:
        ax.plot([mk["x"]], [mk["y"]], linestyle="none", marker="o", markersize=13, markerfacecolor="none",
                markeredgecolor=TEXT, markeredgewidth=1.3, zorder=4)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    if title:
        ax.set_title(title, fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    if marks:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=10, markerfacecolor="none",
                              markeredgecolor=TEXT, markeredgewidth=1.3))
        labels.append(marks[0].get("label", "default"))
    leg = ax.legend(handles, labels, title=legend_title, fontsize=9, title_fontsize=9, frameon=False,
                    loc="best")
    for t in leg.get_texts():
        t.set_color(TEXT)
    # 直接标注：曲线不多于 4 条时在线尾标注（文字为墨色，旁边的彩色线尾标记承担识别）
    if 0 < len(ends) <= 4:
        ax.figure.canvas.draw()
        to_axes = ax.transAxes.inverted()
        pts = [to_axes.transform(ax.transData.transform((x, y))) for _, x, y, _ in ends]
        ys = _spread_labels([p[1] for p in pts], 0.06)
        for (k, x, y, text), p, ya in zip(ends, pts, ys):
            ax.annotate(text, xy=(p[0], p[1]), xycoords="axes fraction", xytext=(p[0] + 0.02, ya),
                        textcoords="axes fraction", fontsize=9, color=TEXT, va="center", ha="left",
                        annotation_clip=False)


# ─────────────────────────────────────────────────────────────────────────────
# 三元热力图（α + β + γ = 1）
# ─────────────────────────────────────────────────────────────────────────────

_SQ3 = math.sqrt(3.0)


def ternary_xy(alpha: float, beta: float, gamma: float) -> Tuple[float, float]:
    """α=1 在左下、β=1 在右下、γ=1 在顶点。"""
    return beta + 0.5 * gamma, 0.5 * _SQ3 * gamma


def ternary_heatmap(
    path: str,
    points: Sequence[Tuple[float, float, float]],
    values: Sequence[float],
    step: float,
    colorbar_label: str,
    title: Optional[str] = None,
    marks: Optional[Sequence[Dict]] = None,
    vertex_names: Tuple[str, str, str] = ("feature", "position", "overlap"),
    percent: bool = True,
) -> None:
    """单纯形网格上的热力图：每个网格点画一个完整的六边形单元（三角格点的 Voronoi 单元，
    边上与顶点的单元不裁剪，保证数值始终落在自己的色块上），单元内写数值（percent=True 时 ×100）。
    NaN 显示为浅灰并写“–”。
    marks: [{"point": (α,β,γ), "label": str, "marker": "o" | "*"}] 叠加标注（默认 / 最优），图例在下方。"""
    vals = np.asarray(values, dtype=float)
    shown = vals * 100.0 if percent else vals
    finite = np.isfinite(shown)
    vmin = float(np.nanmin(shown)) if finite.any() else 0.0
    vmax = float(np.nanmax(shown)) if finite.any() else 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-6
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    ax.set_aspect("equal")
    ax.axis("off")
    r = step / _SQ3  # 六边形外接圆半径（内切圆半径 = step/2）
    angles = np.deg2rad(30.0 + 60.0 * np.arange(6))
    verts, colors = [], []
    for (a, b, g), v in zip(points, shown):
        cx, cy = ternary_xy(a, b, g)
        verts.append(np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)]))
        colors.append(SEQ_BLUE(norm(v)) if np.isfinite(v) else matplotlib.colors.to_rgba(MISSING))
    ax.add_collection(PolyCollection(verts, facecolors=colors, edgecolors=SURFACE, linewidths=1.0, zorder=2))
    fs = 6.5 if step >= 0.1 - 1e-9 else 4.5
    for (a, b, g), v in zip(points, shown):
        cx, cy = ternary_xy(a, b, g)
        if np.isfinite(v):
            ink = SURFACE if norm(v) > 0.6 else TEXT
            ax.text(cx, cy, f"{v:.1f}", ha="center", va="center", fontsize=fs, color=ink, zorder=6)
        else:
            ax.text(cx, cy, "–", ha="center", va="center", fontsize=fs, color=TEXT2, zorder=6)

    handles, labels = [], []
    for mk in marks or []:
        cx, cy = ternary_xy(*mk["point"])
        marker = mk.get("marker", "o")
        size = 17 if marker == "*" else 15
        ax.plot([cx], [cy], linestyle="none", marker=marker, markersize=size, markerfacecolor="none",
                markeredgecolor=mk.get("color", TEXT), markeredgewidth=1.6, zorder=7)
        handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=11, markerfacecolor="none",
                              markeredgecolor=mk.get("color", TEXT), markeredgewidth=1.6))
        labels.append(mk["label"])

    out = r + 0.04  # 标注离开边缘单元的距离
    ax.text(-out * 0.6, -out, f"α = 1\n({vertex_names[0]})", ha="right", va="top", fontsize=10, color=TEXT)
    ax.text(1 + out * 0.6, -out, f"β = 1\n({vertex_names[1]})", ha="left", va="top", fontsize=10, color=TEXT)
    ax.text(0.5, 0.5 * _SQ3 + out, f"γ = 1 ({vertex_names[2]})", ha="center", va="bottom", fontsize=10,
            color=TEXT)
    # 每条边上为 0 的分量（沿外法线方向放在边中点外侧）
    ax.text(0.5, -out, "γ = 0", ha="center", va="top", fontsize=8.5, color=TEXT2)
    ax.text(0.25 - 0.866 * out, 0.25 * _SQ3 + 0.5 * out, "β = 0", ha="center", va="center", fontsize=8.5,
            color=TEXT2, rotation=60)
    ax.text(0.75 + 0.866 * out, 0.25 * _SQ3 + 0.5 * out, "α = 0", ha="center", va="center", fontsize=8.5,
            color=TEXT2, rotation=-60)
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(-0.2, 0.5 * _SQ3 + 0.14)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ_BLUE)
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.01, shrink=0.65)
    cb.set_label(colorbar_label, color=TEXT, fontsize=10)
    cb.outline.set_edgecolor(TEXT2)
    cb.ax.tick_params(colors=TEXT2, labelsize=8.5)
    if handles:
        leg = ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False,
                        fontsize=9, ncol=1)
        for t in leg.get_texts():
            t.set_color(TEXT)
    if title:
        ax.set_title(title, fontsize=11, color=TEXT)
    save(fig, path)
