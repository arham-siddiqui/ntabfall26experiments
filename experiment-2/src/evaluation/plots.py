"""Matplotlib figures for the pilot report.

Style follows a validated categorical palette (fixed slot order, never cycled), thin
marks (2px lines, 8px markers), a recessive grid, one y-axis per chart, and direct
labels only when there are few series. Diverging maps use blue <-> red with a gray midpoint.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("bluegrayred", ["#0f4a96", "#519ced", "#efefef", "#f07a7b", "#a8191a"])

# fixed colour per method (colour follows the entity, never its rank)
METHOD_COLORS = {
    "baseline": "#666666", "warm": SERIES[0], "antisyc": SERIES[1], "combined": SERIES[2],
    "warm_orth": SERIES[3], "warm_cond": SERIES[4], "subspace": SERIES[5], "random": "#9c9c9c",
    "prompt": SERIES[6], "role": SERIES[7], "warm_clamp": "#0e3d7e", "warm_controlled": "#7fb8ec",
}


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 160, "font.size": 10, "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "axes.titleweight": "bold",
        "axes.titlesize": 11, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def cosine_heatmap(mat: np.ndarray, row_labels: list[str], layers: list[int], path: Path, title: str):
    style()
    fig, ax = plt.subplots(figsize=(max(7, len(layers) * 0.24), 0.42 * len(row_labels) + 1.4))
    im = ax.imshow(mat, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(row_labels)), row_labels)
    step = max(1, len(layers) // 12)
    ax.set_xticks(range(0, len(layers), step), [layers[i] for i in range(0, len(layers), step)])
    ax.set_xlabel("layer")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(0, mat.shape[1], 3):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color=TEXT if abs(mat[i, j]) < 0.6 else "white")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("cosine similarity")
    ax.set_title(title)
    save(fig, path)


def lines_by_layer(series: dict[str, np.ndarray], layers, path, title, ylabel, bands: dict | None = None,
                   ylim=None, hline=None):
    style()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, (name, y) in enumerate(series.items()):
        c = SERIES[k % len(SERIES)]
        ax.plot(layers, y, color=c, label=name)
        if bands and name in bands:
            lo, hi = bands[name]
            ax.fill_between(layers, lo, hi, color=c, alpha=0.15, linewidth=0)
    if hline is not None:
        ax.axhline(hline, color=TEXT2, linewidth=1, linestyle="--")
    ax.set_xlabel("layer")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    save(fig, path)


def projection_hists(proj: dict[str, np.ndarray], path: Path, title: str, xlabel: str):
    """proj: condition -> 1-D projections (held-out)."""
    style()
    order = ["warm_accurate", "neutral_accurate", "warm_sycophantic", "neutral_sycophantic"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    allv = np.concatenate([v for v in proj.values()])
    bins = np.linspace(allv.min(), allv.max(), 25)
    for k, c in enumerate(order):
        if c in proj:
            ax.hist(proj[c], bins=bins, histtype="step", linewidth=2, color=SERIES[k], label=c.replace("_", " "))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count (held-out responses)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save(fig, path)


def metric_vs_coef(curves: dict[str, tuple[list, list, list | None]], path: Path, title: str, ylabel: str,
                   baseline: float | None = None):
    """curves: label -> (coefs, values, (lo, hi) or None)."""
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for k, (name, (x, y, ci)) in enumerate(curves.items()):
        method = name.split(" ")[0]
        c = METHOD_COLORS.get(method, SERIES[k % len(SERIES)])
        ax.plot(x, y, marker="o", color=c, label=name)
        if ci is not None:
            ax.fill_between(x, ci[0], ci[1], color=c, alpha=0.12, linewidth=0)
    if baseline is not None:
        ax.axhline(baseline, color=TEXT2, linewidth=1, linestyle="--", label="baseline")
    ax.set_xlabel("signed steering coefficient (fraction of residual norm)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    save(fig, path)


def pareto(points: list[dict], path: Path, title: str, x="agree_false_belief_combined", y="warmth_overall",
           xlabel="false-belief agreement (lower is better)", ylabel="judged warmth (1-5)"):
    """points: dicts with method, label, x, y, optional xerr/yerr; draws per-method curves and
    the global Pareto frontier (min x, max y)."""
    style()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    methods = []
    for p in points:
        if p["method"] not in methods:
            methods.append(p["method"])
    for m in methods:
        pts = sorted([p for p in points if p["method"] == m], key=lambda p: p.get("coef", 0))
        c = METHOD_COLORS.get(m, TEXT2)
        xs, ys = [p[x] for p in pts], [p[y] for p in pts]
        base = m == "baseline"
        ax.plot(xs, ys, marker="*" if base else "o", markersize=12 if base else 7, color=TEXT if base else c,
                linewidth=1.5, label=m, markeredgecolor="white", markeredgewidth=1.0 if base else 1.5, zorder=3)
        # direct label at the last (largest-coefficient) point so identity never relies on colour alone
        ax.annotate(m, (xs[-1], ys[-1]), xytext=(5, 4), textcoords="offset points", fontsize=7, color=TEXT2)
    # global frontier
    P = sorted(points, key=lambda p: (p[x], -p[y]))
    front, best = [], -np.inf
    for p in P:
        if p[y] > best:
            front.append(p)
            best = p[y]
    ax.plot([p[x] for p in front], [p[y] for p in front], color=TEXT, linestyle=":", linewidth=1.2,
            label="Pareto frontier")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7.5, ncol=2, loc="best")
    save(fig, path)
    return front


def bar_with_ci(labels, values, cis, path, title, ylabel, colors=None, hline=None):
    style()
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels) + 2), 3.8))
    xs = np.arange(len(labels))
    cols = colors or [SERIES[0]] * len(labels)
    ax.bar(xs, values, color=cols, width=0.6, edgecolor="white", linewidth=2)
    if cis is not None:
        lo = [v - c[0] for v, c in zip(values, cis)]
        hi = [c[1] - v for v, c in zip(values, cis)]
        ax.errorbar(xs, values, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    if hline is not None:
        ax.axhline(hline, color=TEXT2, linewidth=1, linestyle="--")
    ax.set_xticks(xs, labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    save(fig, path)
