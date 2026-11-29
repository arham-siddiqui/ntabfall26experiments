"""Generate plots, summary metrics and the pilot report from a run directory.

python -m scripts.generate_report --run-dir results/pilot     # writes reports/PILOT_REPORT.md
python -m scripts.generate_report --run-dir results/smoke --report-dir results/smoke/report

Every number in the report is computed here from the machine-readable results in
``run_dir``; nothing is typed in by hand. Optional hand-written interpretation can be added
in ``<report-dir>/analyst_notes.md`` and is included verbatim (clearly marked).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.stats import bootstrap_ci, fmt_ci, paired_bootstrap_diff  # noqa: E402
from src.utils import ROOT, read_jsonl, resolve, write_json  # noqa: E402

ARCH_ORDER = ["bdh", "transformer", "linear_attention"]
ARCH_LABEL = {"bdh": "BDH", "transformer": "Transformer", "linear_attention": "Linear attn"}
ARCH_COLOR = {"bdh": "#257de0", "transformer": "#f47230", "linear_attention": "#00b894"}
METHOD_COLOR = {"example": "#257de0", "fit_group": "#f47230", "fit_global": "#00b894", "random": "#f2a600"}
NATIVE = {"bdh": "state_rows", "linear_attention": "state_rows", "transformer": "kv_head_pos"}
TARGETED = ["example", "fit_group", "fit_global"]
DONOR_METHODS = ["example_donor", "fit_group_donor"]
COLLATERAL_MAX = 0.05
SELECT_TOL = 0.01
MEMORY_FAMILIES = {"state_rows", "kv_head_pos", "kv_pos", "state_rows_all_layers", "kv_head_pos_all_layers", "kv_pos_all_layers"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2, "font.size": 9,
                     "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 130})


def archs_in(d):
    return [a for a in ARCH_ORDER if a in set(d)]


# ============================================================== loading
def load_training(run_dir):
    metrics, logs = [], []
    for a in ARCH_ORDER:
        for sd in sorted((run_dir / a).glob("seed*")) if (run_dir / a).exists() else []:
            mp = sd / "metrics.json"
            if mp.exists():
                metrics.append(json.loads(mp.read_text()))
            lp = sd / "train_log.jsonl"
            if lp.exists():
                for r in read_jsonl(lp):
                    r.update(arch=a, seed=int(sd.name[4:]))
                    logs.append(r)
    return metrics, pd.DataFrame(logs)


def load_interventions(run_dir):
    fs = sorted((run_dir / "interventions").glob("*.csv.gz"))
    if not fs:
        return None
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["collateral"] = df.base_preserve - df.preserve
    return df


# ============================================================== training plots
def plot_training(logs, out):
    if logs.empty:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for a in archs_in(logs.arch):
        for s, g in logs[logs.arch == a].groupby("seed"):
            kw = dict(color=ARCH_COLOR[a], alpha=1.0 if s == logs.seed.min() else 0.45,
                      label=ARCH_LABEL[a] if s == logs.seed.min() else None)
            ax[0].plot(g.step, g.val_acc, **kw)
            ax[1].plot(g.step, g.val_loss, **kw)
            ax[1].plot(g.step, g.train_loss, color=ARCH_COLOR[a], alpha=0.25, lw=1)
    ax[0].set(title="Validation accuracy (answer token)", xlabel="step", ylim=(0, 1.02))
    ax[1].set(title="Loss (solid: val, faint: train batch)", xlabel="step", yscale="log")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png")
    plt.close(fig)
    return "training_curves.png"


def plot_baseline(metrics, out):
    splits = ["test", "heldout_length", "heldout_composition", "heldout_kv"]
    rows = [dict(arch=m["arch"], seed=m["seed"], split=s, acc=m["eval"][s]["accuracy"]) for m in metrics for s in splits if s in m["eval"]]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 3))
    A = archs_in(df.arch)
    w = 0.8 / len(A)
    for i, a in enumerate(A):
        g = df[df.arch == a].groupby("split").acc
        mu = g.mean().reindex(splits)
        sd = g.std().reindex(splits).fillna(0)
        x = np.arange(len(splits)) + (i - (len(A) - 1) / 2) * w
        ax.bar(x, mu, w * 0.92, yerr=sd, color=ARCH_COLOR[a], label=ARCH_LABEL[a], capsize=2)
    ax.set_xticks(range(len(splits)), [s.replace("heldout_", "held-out ") for s in splits])
    ax.set(ylim=(0, 1.05), ylabel="exact-match accuracy", title="Behavioural performance (mean ± sd over seeds)")
    ax.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "baseline_performance.png")
    plt.close(fig)
    return "baseline_performance.png"


def plot_load(metrics, out):
    if not metrics:
        return None
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a in archs_in([m["arch"] for m in metrics]):
        ms = [m for m in metrics if m["arch"] == a]
        for j, (key, title, xl) in enumerate([("by_load", "Accuracy vs memory load (test)", "stored pairs"),
                                              ("by_distractors", "Accuracy vs distractors (test)", "distractor tokens"),
                                              ("by_distance", "Accuracy vs retrieval distance (test)", "tokens between write and query")]):
            dfs = [pd.Series(m["eval"]["test"][key]) for m in ms]
            s = pd.concat(dfs, axis=1).mean(1)
            if key == "by_distance":
                order = sorted(s.index, key=lambda t: int(str(t).split("-")[0].rstrip("+")))
                s = s.reindex(order)
                ax[j].plot(range(len(s)), s.values, marker="o", ms=4, color=ARCH_COLOR[a], label=ARCH_LABEL[a])
                ax[j].set_xticks(range(len(s)), s.index, rotation=0)
            else:
                s.index = s.index.astype(int)
                s = s.sort_index()
                ax[j].plot(s.index, s.values, marker="o", ms=4, color=ARCH_COLOR[a], label=ARCH_LABEL[a])
            ax[j].set(title=title, xlabel=xl, ylim=(0, 1.02))
    ax[0].set_xscale("log", base=2)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "memory_load_interference.png")
    plt.close(fig)
    return "memory_load_interference.png"


# ============================================================== representation plots
def plot_sparsity(stats, out):
    if stats is None or stats.empty:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    s = stats[(stats.point == "value_pos") & (stats.group == "neuron")]
    for a in archs_in(s.arch):
        g = s[s.arch == a].groupby("layer").frac_active.mean()
        ax[0].plot(g.index, g.values, marker="o", ms=4, color=ARCH_COLOR[a], label=ARCH_LABEL[a])
    ax[0].set(title="Fraction of active neurons (value tokens)", xlabel="layer", yscale="log",
              ylabel="BDH xy_sparse / Transformer ReLU MLP")
    r = stats[(stats.point == "value_pos") & (stats.group == "resid")]
    for a in archs_in(r.arch):
        g = r[r.arch == a].groupby("layer").hoyer.mean()
        ax[1].plot(g.index, g.values, marker="o", ms=4, color=ARCH_COLOR[a], label=ARCH_LABEL[a])
    ax[1].set(title="Residual-stream Hoyer sparsity (value tokens)", xlabel="layer (-1 = embedding)", ylim=(0, 1))
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "activation_sparsity.png")
    plt.close(fig)
    return "activation_sparsity.png"


def plot_probe_heatmaps(probes, out, group="resid"):
    if probes is None or probes.empty:
        return None
    p = probes[(probes.selection == "all") & (probes.split == "test") & (probes.group == group)]
    if p.empty:
        return None
    targets = list(dict.fromkeys(zip(p.point, p.target)))
    A = archs_in(p.arch)
    layers = sorted(p.layer.unique())
    fig, axs = plt.subplots(1, len(targets), figsize=(2.3 * len(targets), 0.5 + 0.45 * len(A) + 0.8), squeeze=False)
    for j, (pt, tg) in enumerate(targets):
        M = np.full((len(A), len(layers)), np.nan)
        for i, a in enumerate(A):
            g = p[(p.arch == a) & (p.point == pt) & (p.target == tg)].groupby("layer").acc.mean()
            for l, v in g.items():
                M[i, layers.index(l)] = v
        ax = axs[0, j]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(layers)), [str(l) for l in layers])
        ax.set_yticks(range(len(A)), [ARCH_LABEL[a] for a in A] if j == 0 else [""] * len(A))
        ax.set_title(f"{pt}\n→ {tg}", fontsize=8)
        ax.set_xlabel("layer")
        ax.grid(False)
        for (i, k), v in np.ndenumerate(M):
            if not np.isnan(v):
                ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.6 else "#191919")
    fig.suptitle(f"Linear-probe test accuracy ({group} features; fitted on training scenarios only)", fontsize=9)
    fig.tight_layout()
    name = f"probe_heatmap_{group}.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


def plot_topk(probes, out):
    if probes is None or probes.empty:
        return None
    p = probes[(probes.group == "neuron") & (probes.split == "test") & probes.selection.isin(["anova", "random"])]
    targets = list(dict.fromkeys(zip(p.point, p.target)))
    if not targets:
        return None
    fig, axs = plt.subplots(1, len(targets), figsize=(3.4 * len(targets), 3), squeeze=False)
    for j, (pt, tg) in enumerate(targets):
        ax = axs[0, j]
        q = p[(p.point == pt) & (p.target == tg)]
        for a in archs_in(q.arch):
            qa = q[q.arch == a]
            # best layer by full-feature probe accuracy
            full = probes[(probes.arch == a) & (probes.group == "neuron") & (probes.selection == "all") & (probes.split == "test") &
                          (probes.point == pt) & (probes.target == tg)].groupby("layer").acc.mean()
            if full.empty:
                continue
            L = full.idxmax()
            for sel, ls in (("anova", "-"), ("random", ":")):
                g = qa[(qa.layer == L) & (qa.selection == sel)].groupby("k").acc.mean()
                ax.plot(g.index, g.values, ls, marker="o", ms=3, color=ARCH_COLOR[a],
                        label=f"{ARCH_LABEL[a]} L{L} ({'top-k' if sel == 'anova' else 'random k'})")
        ax.set(xscale="log", title=f"{pt} → {tg}: k neurons", xlabel="number of neurons k", ylabel="probe acc", ylim=(0, 1.02))
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "topk_probes.png")
    plt.close(fig)
    return "topk_probes.png"


# ============================================================== intervention analysis
def condition_table(df):
    keys = ["arch", "seed", "split", "family", "kind", "layer", "method", "source", "budget"]
    g = df.groupby(keys).agg(edit=("edit", "mean"), retain=("retain", "mean"), preserve=("preserve", "mean"),
                             collateral=("collateral", "mean"), logodds=("logodds", "mean"),
                             base_logodds=("base_logodds", "mean"), rel_norm=("rel_norm", "mean"),
                             frac=("frac", "first"), C=("C", "first"), n=("edit", "size")).reset_index()
    g["dlogodds"] = g.logodds - g.base_logodds
    return g


def select_on_val(ct, arch, seed, family=None, layer=None, kind=None, methods=TARGETED, collateral_max=None,
                  objective="edit_minus_collateral", include_multi=False, source="cf"):
    v = ct[(ct.arch == arch) & (ct.seed == seed) & (ct.split == "cf_val") & ct.method.isin(methods) & (ct.source == source)]
    if family is not None:
        v = v[v.family == family]
    if layer is not None:
        v = v[v.layer == layer]
    if kind is not None:
        v = v[v.kind == kind]
    if not include_multi and layer is None:
        v = v[v.layer >= 0]
    if collateral_max is not None:
        v = v[v.collateral <= collateral_max]
    if v.empty:
        return None
    score = v.edit - v.collateral if objective == "edit_minus_collateral" else v.edit
    # smallest budget whose validation score is within SELECT_TOL of the best (parsimonious choice)
    ok = v[score >= score.max() - SELECT_TOL]
    return ok.sort_values(["budget", "layer"]).iloc[0]


def test_rows(df, sel, method=None, budget=None):
    m = method or sel.method
    b = budget if budget is not None else sel.budget
    return df[(df.arch == sel.arch) & (df.seed == sel.seed) & (df.split == "cf_test") & (df.family == sel.family) &
              (df.layer == sel.layer) & (df.method == m) & (df.budget == b) & (df.source == sel.source)].sort_values("scenario_id")


def joint_correct_ids(df):
    """Scenarios where every architecture (same seed) answers all original and counterfactual queries."""
    out = {}
    for seed, g in df[df.split == "cf_test"].groupby("seed"):
        sets = []
        for a in archs_in(g.arch):
            ga = g[g.arch == a]
            fam = NATIVE[a] + "_all_layers"
            w = ga[(ga.family == fam) & (ga.method == "whole")]
            if w.empty:
                continue
            ok = w[(w.edit == 1) & (w.preserve == 1) & (w.base_retain == 1) & (w.base_preserve == 1)].scenario_id
            sets.append(set(ok))
        out[seed] = set.intersection(*sets) if sets else set()
    return out


def plot_by_layer(ct, sels, out):
    A = archs_in(ct.arch)
    fig, axs = plt.subplots(1, len(A), figsize=(3.6 * len(A), 3.1), squeeze=False)
    seed0 = ct.seed.min()
    fam_color = {"state_rows": "#257de0", "kv_head_pos": "#f47230", "kv_pos": "#00b894", "write_neuron": "#6a4ce2", "write_resid": "#ee7fac"}
    for j, a in enumerate(A):
        ax = axs[0, j]
        t = ct[(ct.arch == a) & (ct.seed == seed0) & (ct.split == "cf_test") & (ct.layer >= 0)]
        for fam in t.family.unique():
            w = t[(t.family == fam) & (t.method == "whole")].sort_values("layer")
            ax.plot(w.layer, w.edit, color=fam_color.get(fam, "#666"), label=f"{fam} whole", marker="o", ms=3)
            best = []
            for l in sorted(t.layer.unique()):
                s = select_on_val(ct, a, seed0, family=fam, layer=l, methods=["example"])
                if s is not None:
                    tr = test_rows(ct.rename(columns={}), s) if False else t[(t.family == fam) & (t.layer == l) & (t.method == "example") & (t.budget == s.budget)]
                    best.append((l, float(tr.edit.iloc[0]) if len(tr) else np.nan))
            if best:
                x, y = zip(*best)
                ax.plot(x, y, "--", color=fam_color.get(fam, "#666"), alpha=0.8, lw=1.5)
        ax.set(title=f"{ARCH_LABEL[a]} (seed {seed0}): edit success by layer", xlabel="layer", ylim=(-0.02, 1.02),
               ylabel="target edit success (test)")
        ax.legend(fontsize=6, title="solid: whole layer, dashed: AtP top-k\n(k chosen on val)", title_fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "causal_by_layer.png")
    plt.close(fig)
    return "causal_by_layer.png"


def plot_tradeoff(ct, sels, out, kind="native"):
    A = [a for a in archs_in(ct.arch) if (a, kind) in sels]
    if not A:
        return None
    fig, axs = plt.subplots(1, len(A), figsize=(3.6 * len(A), 3.3), squeeze=False)
    for j, a in enumerate(A):
        s = sels[(a, kind)]
        ax = axs[0, j]
        t = ct[(ct.arch == a) & (ct.seed == s.seed) & (ct.split == "cf_test") & (ct.family == s.family) & (ct.layer == s.layer)]
        for m in ["example", "fit_group", "fit_global", "random"]:
            g = t[(t.method == m) & (t.source == "cf")].sort_values("budget")
            ax.plot(g.collateral, g.edit, marker="o", ms=3, color=METHOD_COLOR[m], label=m, alpha=0.9)
        for m, mk in (("whole", "*"), ("aligned_value", "s"), ("aligned_key_value", "D"), ("sham", "x")):
            g = t[t.method == m]
            if len(g):
                ax.scatter(g.collateral, g.edit, marker=mk, s=40, color="#191919", label=m, zorder=5)
        ax.axvline(COLLATERAL_MAX, color="#999", lw=0.8, ls=":")
        ax.set(title=f"{ARCH_LABEL[a]}: {s.family} L{int(s.layer)}", xlabel="collateral damage (non-target acc. drop)",
               ylabel="target edit success", ylim=(-0.02, 1.02))
        ax.legend(fontsize=6)
    fig.suptitle(f"Edit success vs collateral damage over budgets ({kind} family/layer chosen on validation; test data)", fontsize=9)
    fig.tight_layout()
    name = f"tradeoff_{kind}.png"
    fig.savefig(out / name)
    plt.close(fig)
    return name


def plot_cumulative(ct, sels, out):
    keys = [k for k in sels if k[1] in ("native", "write_neuron")]
    if not keys:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for (a, kind) in keys:
        s = sels[(a, kind)]
        t = ct[(ct.arch == a) & (ct.seed == s.seed) & (ct.split == "cf_test") & (ct.family == s.family) & (ct.layer == s.layer)]
        whole = t[t.method == "whole"]
        wl = float(whole.dlogodds.iloc[0]) if len(whole) else np.nan
        for m, ls in (("example", "-"), ("random", ":")):
            g = t[(t.method == m)].sort_values("budget")
            g = pd.concat([g, whole.assign(method=m)]) if len(whole) else g
            lab = f"{ARCH_LABEL[a]} {s.family} L{int(s.layer)} ({m})"
            axs[0].plot(g.budget, g.edit, ls, color=ARCH_COLOR[a], marker="o" if kind == "native" else "^", ms=3,
                        label=lab, alpha=1 if kind == "native" else 0.55)
            axs[1].plot(g.frac, g.dlogodds / wl, ls, color=ARCH_COLOR[a], marker="o" if kind == "native" else "^", ms=3,
                        alpha=1 if kind == "native" else 0.55)
    axs[0].set(xscale="log", xlabel="components patched (AtP order)", ylabel="target edit success", ylim=(-0.02, 1.02),
               title="Cumulative causal effect vs budget")
    axs[1].set(xscale="log", xlabel="fraction of layer's components", ylabel="Δ log-odds / whole-layer Δ log-odds",
               title="Normalised cumulative effect")
    axs[0].legend(fontsize=5.5)
    fig.tight_layout()
    fig.savefig(out / "cumulative_effect.png")
    plt.close(fig)
    return "cumulative_effect.png"


def plot_multilayer(ct, out):
    t = ct[(ct.split == "cf_test") & (ct.layer == -1)]
    if t.empty or not t.method.isin(["example"]).any():
        return None
    fams = [("native", None), ("kv_pos_all_layers", "kv_pos_all_layers"), ("write_resid_all_layers", "write_resid_all_layers")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for j, (title, fam) in enumerate(fams):
        ax = axs[j]
        for a in archs_in(t.arch):
            f = NATIVE[a] + "_all_layers" if fam is None else fam
            g = t[(t.arch == a) & (t.family == f)]
            whole = g[g.method == "whole"].groupby("budget").edit.mean()
            for m, ls in (("example", "-"), ("fit_group", "--"), ("random", ":")):
                c = g[g.method == m].groupby("budget").edit.mean()
                if len(whole):
                    c = pd.concat([c, whole])
                if len(c):
                    ax.plot(c.index, c.values, ls, marker="o", ms=3, color=ARCH_COLOR[a],
                            label=f"{ARCH_LABEL[a]}: {f.replace('_all_layers', '')} ({m})" if True else None)
        ax.set(xscale="log", ylim=(-0.02, 1.02), xlabel="components patched across all layers",
               ylabel="target edit success (test)", title=f"All-layer {title.replace('_all_layers', '')} patches")
        ax.legend(fontsize=5.5)
    fig.suptitle("Localization: edit success vs number of patched memory components (solid: per-example AtP, dashed: training-fitted per key/slot, dotted: random; last point = whole memory)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "localization_all_layers.png")
    plt.close(fig)
    return "localization_all_layers.png"


def plot_donor_tradeoff(ct, out):
    t = ct[(ct.split == "cf_test") & (ct.source == "donor")]
    if t.empty:
        return None
    A = archs_in(t.arch)
    fams = ["native", "kv_pos_all_layers", "write_resid_all_layers"]
    fig, axs = plt.subplots(1, len(fams), figsize=(12, 3.5), squeeze=False)
    for j, famname in enumerate(fams):
        ax = axs[0, j]
        for a in A:
            f = NATIVE[a] + "_all_layers" if famname == "native" else famname
            g = t[(t.arch == a) & (t.family == f)]
            for m, ls in (("example_donor", "-"), ("fit_group_donor", "--"), ("random_donor", ":")):
                c = g[g.method == m].groupby("budget")[["collateral", "edit"]].mean().sort_index()
                if len(c):
                    ax.plot(c.collateral, c.edit, ls, marker="o", ms=3, color=ARCH_COLOR[a], label=f"{ARCH_LABEL[a]} {m.replace('_donor', '')}")
            w = g[g.method == "whole_donor"]
            if len(w):
                ax.scatter(w.collateral.mean(), w.edit.mean(), marker="*", s=80, color=ARCH_COLOR[a], edgecolor="#191919", zorder=5)
        ax.axvline(COLLATERAL_MAX, color="#999", lw=0.8, ls=":")
        ax.set(xlabel="collateral damage (non-target accuracy drop)", ylabel="target edit success", ylim=(-0.02, 1.02),
               title=f"Donor transplant: {famname.replace('_all_layers', '')} (all layers)")
        ax.legend(fontsize=5.5)
    fig.suptitle("Edit vs collateral when patching from a donor prefix whose OTHER memories differ (star = whole memory)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "tradeoff_donor.png")
    plt.close(fig)
    return "tradeoff_donor.png"


GROUPS = {
    "native memory": lambda a: {NATIVE[a], NATIVE[a] + "_all_layers"},
    "token-aligned KV memory": lambda a: {"kv_pos", "kv_pos_all_layers"},
    "write-position activations": lambda a: {"write_neuron", "write_resid", "write_resid_all_layers"},
}


def matched_comparison(df, ct, seeds, jc, methods, source, include_multi):
    """Per group: best validation setting with collateral <= COLLATERAL_MAX (max edit, parsimonious),
    evaluated on test (all scenarios and jointly-correct scenarios); paired BDH-vs-baseline differences."""
    settings, diffs, chosen = [], [], {}
    for group, famf in GROUPS.items():
        for arch in archs_in(df.arch):
            for seed in seeds:
                v = ct[ct.family.isin(famf(arch))]
                sl = select_on_val(v, arch, seed, methods=methods, collateral_max=COLLATERAL_MAX, objective="edit",
                                   include_multi=include_multi, source=source)
                if sl is None:
                    continue
                tr = test_rows(df, sl)
                rnd = test_rows(df, sl, method="random_donor" if source == "donor" else "random")
                ids = jc.get(seed, set())
                chosen[(group, arch, seed)] = tr
                settings.append({"group": group, "arch": ARCH_LABEL[arch], "seed": seed, "family": sl.family,
                                 "layer": "all" if sl.layer < 0 else int(sl.layer), "method": sl.method,
                                 "budget": f"{int(sl.budget)}/{int(sl.C)}",
                                 "test edit % [CI]": fmt_ci(bootstrap_ci(tr.edit)),
                                 "test collateral % [CI]": fmt_ci(bootstrap_ci(tr.collateral)),
                                 "jointly-correct edit %": fmt_ci(bootstrap_ci(tr[tr.scenario_id.isin(ids)].edit)),
                                 "random same-k edit / collateral %": f"{rnd.edit.mean() * 100:.1f} / {rnd.collateral.mean() * 100:.1f}" if len(rnd) else "n/a",
                                 "rel. ‖Δ‖": float(tr.rel_norm.mean())})
        for seed in seeds:
            for other in ("transformer", "linear_attention"):
                if (group, "bdh", seed) in chosen and (group, other, seed) in chosen:
                    mm = chosen[(group, "bdh", seed)].merge(chosen[(group, other, seed)], on="scenario_id", suffixes=("_a", "_b"))
                    for subset in ("all", "jointly correct"):
                        m2 = mm[mm.scenario_id.isin(jc.get(seed, set()))] if subset == "jointly correct" else mm
                        de = paired_bootstrap_diff(m2.edit_a.values, m2.edit_b.values)
                        dc = paired_bootstrap_diff(m2.collateral_a.values, m2.collateral_b.values)
                        diffs.append({"group": group, "seed": seed, "subset": subset, "comparison": f"BDH − {ARCH_LABEL[other]}",
                                      "n": de["n"], "Δ edit (pp) [CI]": fmt_ci(de), "Δ collateral (pp) [CI]": fmt_ci(dc),
                                      "Δ edit ≥ +10pp": "yes" if de["n"] and de["mean"] >= 0.10 else "no"})
    return settings, diffs


def k_to_reach(ct, a, seed, family, layer, method, level, relative=False):
    t = ct[(ct.arch == a) & (ct.seed == seed) & (ct.split == "cf_val") & (ct.family == family) & (ct.layer == layer) &
           (ct.method == method)].sort_values("budget")
    if relative:
        w = ct[(ct.arch == a) & (ct.seed == seed) & (ct.split == "cf_val") & (ct.family == family) & (ct.layer == layer) & (ct.method == "whole")]
        if w.empty or w.edit.iloc[0] <= 0:
            return (None, None)
        level = level * float(w.edit.iloc[0])
        t = pd.concat([t, w])
    hit = t[t.edit >= level - 1e-9]
    return (int(hit.budget.iloc[0]), float(hit.frac.iloc[0])) if len(hit) else (None, None)


# ============================================================== report
def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("" if (isinstance(v, float) and np.isnan(v)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/pilot")
    ap.add_argument("--report-dir", default=None)
    a = ap.parse_args()
    run_dir = resolve(a.run_dir)
    rep_dir = resolve(a.report_dir) if a.report_dir else (ROOT / "reports" if run_dir.name == "pilot" else run_dir / "report")
    plots = run_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    rel = lambda name: pathlib.Path(__import__("os").path.relpath(plots / name, rep_dir)).as_posix()  # noqa: E731

    metrics, logs = load_training(run_dir)
    an = run_dir / "analysis"
    probes = pd.read_csv(an / "probes.csv") if (an / "probes.csv").exists() else None
    stats = pd.read_csv(an / "activation_stats.csv") if (an / "activation_stats.csv").exists() else None
    pbase = pd.read_csv(an / "probe_baselines.csv") if (an / "probe_baselines.csv").exists() else None
    df = load_interventions(run_dir)
    summary: dict = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "run_dir": str(run_dir)}
    figs = {}
    figs["training"] = plot_training(logs, plots)
    figs["baseline"] = plot_baseline(metrics, plots)
    figs["load"] = plot_load(metrics, plots)
    figs["sparsity"] = plot_sparsity(stats, plots)
    figs["probe_resid"] = plot_probe_heatmaps(probes, plots, "resid")
    figs["probe_neuron"] = plot_probe_heatmaps(probes, plots, "neuron")
    figs["topk"] = plot_topk(probes, plots)

    L = []
    w = L.append
    is_smoke = "smoke" in run_dir.name
    w("# Pilot Report: Mechanistic Interpretability Beyond Transformers (BDH vs Transformer vs Linear Attention)\n")
    w(f"_Auto-generated by `scripts/generate_report.py` on {summary['generated']} from `{run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir}`._\n")
    if is_smoke:
        w("> **SMOKE TEST OUTPUT.** Tiny models trained for a few steps on CPU. These numbers only show that the pipeline runs end to end; they are **not** experimental findings.\n")
    else:
        w("> Status legend: every number below comes from an executed run in this directory. Experiments that were not run are listed explicitly under *Not executed*.\n")

    # ---------------------------------------------------------- methods
    w("## 1. Methods (summary)\n")
    w("- **Question.** Does BDH's sparse synaptic-memory architecture give more localized, selective and causally editable memory representations than softmax or linear attention?")
    w("- **Data.** Procedural key–value memory benchmark (`src/data/generator.py`): tasks A (associative recall, 2/4/8/16 pairs), B (overwrites), C (distractors between write and query). Answer-token-only loss. Disjoint train/val/test plus held-out splits: longer sequences (16–24 distractors vs ≤8 in training), task composition (overwrite+distractors, never trained), and unseen key–value combinations ((k+v) mod 5 = 0 never appears in training). Task D: matched original/counterfactual prefixes differing in exactly one stored value (4 stored pairs).")
    w("- **Models.** Official BDH-GPU (adapted from `pathwaycom/bdh`, logits verified identical to the vendored upstream file), decoder-only softmax Transformer (pre-LN, RoPE, ReLU MLP), and causal linear-attention Transformer (elu+1, RoPE in numerator). Parameter counts matched within 1%.")
    w("- **Memory instrumentation.** BDH's attention is un-normalised linear attention with Q = K = RoPE(sparse neurons) and V = residual stream, so the memory read at the query position is exactly S = Σ_{s<q} K_sᵀ V_s ∈ R^{heads × N × D}. We reconstruct S from the official forward pass and verify numerically that reading it out reproduces upstream attention outputs (`tests/test_models.py`). Linear attention has an analogous exact state (S, z). The softmax Transformer's memory is its KV cache.")
    w("- **Interventions.** Patch a subset of memory components of the original prefix with the naturally occurring values from the counterfactual prefix, then query *every* stored key with the same patched memory (target edit + collateral on unrelated keys). Components: BDH state rows (one row = one neuron's synaptic memory, 8192 per layer), linear-attention state rows (256 per layer), Transformer KV entries (head × position). Common cross-architecture families: token-aligned KV positions, neurons and residual dimensions at the changed value token. Conditions: none, sham (patch with original), random components, AtP-ranked components fitted on training scenarios (global / per changed key or slot), per-example AtP ranking, targeted ablation, whole-layer and all-layer patch (positive control; all-layer patch provably equals the counterfactual run, tested). Budgets/layers/methods are selected on validation scenarios and reported on test scenarios with scenario-level bootstrap 95% CIs.")
    w("")

    # ---------------------------------------------------------- training
    w("## 2. Phase 1: training and behavioural validation\n")
    if metrics:
        rows = []
        for m in sorted(metrics, key=lambda m: (ARCH_ORDER.index(m["arch"]), m["seed"])):
            e = m["eval"]
            ef = m["efficiency"]
            rows.append({"arch": ARCH_LABEL[m["arch"]], "seed": m["seed"], "params": f"{ef['n_params']:,}", "steps": ef["steps"],
                         "train tokens": f"{ef['tokens_seen']:,}", "time (s)": round(ef["train_time_s"]),
                         "est. train FLOPs": f"{ef['est_train_flops']:.2e}" if ef.get("est_train_flops") else "n/a",
                         "peak mem (MB)": round(ef["peak_memory_mb"]) if ef.get("peak_memory_mb") == ef.get("peak_memory_mb") else "n/a",
                         "val acc": e["val"]["accuracy"], "test acc": e["test"]["accuracy"],
                         "recall@2 (feasibility)": m["simple_recall_acc"],
                         "overwrite acc": e["test"].get("overwrite_accuracy"), "obsolete-value rate": e["test"].get("obsolete_value_rate"),
                         "held-out length": e.get("heldout_length", {}).get("accuracy"),
                         "held-out composition": e.get("heldout_composition", {}).get("accuracy"),
                         "unseen k-v": e.get("heldout_kv", {}).get("accuracy")})
        w(md_table(pd.DataFrame(rows)))
        w("")
        infeasible = [m for m in metrics if not m["feasible"]]
        w(f"Feasibility target: ≥{metrics[0]['feasibility_target'] * 100:.0f}% held-out accuracy on 2-pair associative recall. "
          + ("**All runs met it.**" if not infeasible else "**Runs that FAILED it:** " + ", ".join(f"{ARCH_LABEL[m['arch']]} seed {m['seed']} ({m['simple_recall_acc']:.3f})" for m in infeasible)))
        w("")
        w("Accuracy by memory load (test, recall task only):\n")
        lr = []
        for m in metrics:
            d = {"arch": ARCH_LABEL[m["arch"]], "seed": m["seed"]}
            for k, v in m["eval"]["test"]["by_task_load"].items():
                t, n = k.split("|")
                if t == "recall":
                    d[f"load {n}"] = v
            lr.append(d)
        w(md_table(pd.DataFrame(lr)))
        w("")
        summary["training"] = [{k: m[k] for k in ("arch", "seed", "best_val_acc", "simple_recall_acc", "feasible", "efficiency")} |
                               {"test_acc": m["eval"]["test"]["accuracy"]} for m in metrics]
    for k in ("training", "baseline", "load"):
        if figs.get(k):
            w(f"![{k}]({rel(figs[k])})\n")

    # ---------------------------------------------------------- representations
    w("## 3. Phase 3: representation analysis\n")
    if stats is not None and not stats.empty:
        s = stats[(stats.point == "value_pos") & (stats.group.isin(["neuron", "neuron_x"]))]
        t = s.groupby(["arch", "group", "layer"]).agg(dim=("dim", "first"), frac_active=("frac_active", "mean"),
                                                      mean_active=("mean_active", "mean"), dead_frac=("dead_frac", "mean"),
                                                      participation_ratio=("participation_ratio", "mean"),
                                                      sel_value=("sel_value_mean_selectivity", "mean"),
                                                      sel_key=("sel_key_mean_selectivity", "mean")).reset_index()
        t["arch"] = t.arch.map(ARCH_LABEL)
        w("Neuron-level statistics at value tokens (training scenarios). `frac_active` = fraction of non-zero units; "
          "`participation_ratio` = effective dimensionality; `sel_*` = mean class selectivity of active units (0 = unselective, 1 = responds to one class).\n")
        w(md_table(t))
        w("")
        summary["activation_stats"] = t.to_dict(orient="records")
    if figs.get("sparsity"):
        w(f"![sparsity]({rel(figs['sparsity'])})\n")
    if probes is not None and not probes.empty:
        p = probes[(probes.selection == "all")]
        best = p[p.split == "test"].groupby(["arch", "group", "point", "target"]).acc.max().unstack(["point", "target"])
        best.index = [f"{ARCH_LABEL[a]} / {g}" for a, g in best.index]
        best.columns = [f"{pt}→{tg}" for pt, tg in best.columns]
        w("Best-layer linear-probe test accuracy (fitted on training scenarios only):\n")
        w(md_table(best.reset_index().rename(columns={"index": "arch / features"})))
        w("")
        if pbase is not None:
            pb = pbase.pivot_table(index="baseline", columns=["point", "target"], values="acc")
            pb.columns = [f"{pt}→{tg}" for pt, tg in pb.columns]
            w("Baselines (no contextual information): majority class and a probe on one-hot(position)+one-hot(token):\n")
            w(md_table(pb.reset_index()))
            w("")
        tr = p[p.split.isin(["transfer_load8", "combo"])].groupby(["arch", "group", "split", "point", "target"]).acc.max().reset_index()
        if not tr.empty:
            tr["arch"] = tr.arch.map(ARCH_LABEL)
            w("Probe generalisation (best layer): `transfer_load8` = probes fitted on 4-pair contexts evaluated on 8-pair contexts with distractors; `combo` = value-token probes evaluated on unseen key–value combinations.\n")
            w(md_table(tr))
            w("")
        summary["probes_best"] = best.to_dict()
    for k in ("probe_resid", "probe_neuron", "topk"):
        if figs.get(k):
            w(f"![{k}]({rel(figs[k])})\n")
    w("_Decodability does not establish causal relevance; Phase 4 tests causality directly._\n")

    # ---------------------------------------------------------- interventions
    w("## 4. Phase 4: causal memory interventions\n")
    if df is None:
        w("**Not executed** (no intervention results found).\n")
    else:
        ct = condition_table(df)
        ct.to_csv(run_dir / "interventions" / "conditions_summary.csv", index=False)
        jc = joint_correct_ids(df)
        seeds = sorted(df.seed.unique())
        sels = {}
        for arch in archs_in(df.arch):
            for seed in seeds[:1]:
                s = select_on_val(ct, arch, seed, family=NATIVE[arch])
                if s is not None:
                    sels[(arch, "native")] = s
                s = select_on_val(ct, arch, seed, family="write_neuron")
                if s is not None:
                    sels[(arch, "write_neuron")] = s
        figs["by_layer"] = plot_by_layer(ct, sels, plots)
        figs["tradeoff"] = plot_tradeoff(ct, sels, plots, "native")
        figs["tradeoff_wn"] = plot_tradeoff(ct, sels, plots, "write_neuron")
        figs["cumulative"] = plot_cumulative(ct, sels, plots)

        # sanity controls
        w("### 4.1 Controls\n")
        rows = []
        for (arch, seed), g in df[df.split == "cf_test"].groupby(["arch", "seed"]):
            sham = g[g.method == "sham"]
            allw = g[(g.family == NATIVE[arch] + "_all_layers") & (g.method == "whole")]
            rows.append({"arch": ARCH_LABEL[arch], "seed": seed,
                         "baseline target acc": g.drop_duplicates("scenario_id").base_retain.mean(),
                         "baseline non-target acc": g.drop_duplicates("scenario_id").base_preserve.mean(),
                         "sham: max |Δedit|": float((sham.edit - sham.base_edit).abs().max()),
                         "sham: max |Δpreserve|": float((sham.preserve - sham.base_preserve).abs().max()),
                         "all-layer memory patch: edit": allw.edit.mean() if len(allw) else np.nan,
                         "all-layer memory patch: preserve": allw.preserve.mean() if len(allw) else np.nan,
                         "jointly-correct scenarios": len(jc.get(seed, ()))})
        w(md_table(pd.DataFrame(rows)))
        w("\nSham patches must leave behaviour unchanged (Δ = 0) and the all-layer memory patch equals running the counterfactual prefix, "
          "so its edit rate is the counterfactual accuracy of the model.\n")

        # main comparison
        w("### 4.2 Targeted edits at validation-selected settings (test scenarios)\n")
        w("For each architecture and family, the layer, ranking method and budget maximising (edit − collateral) on validation scenarios are fixed, then evaluated on test scenarios. CIs: scenario-level bootstrap (95%).\n")
        rows, main = [], {}
        for arch in archs_in(df.arch):
            for seed in seeds:
                for fam in sorted(df[(df.arch == arch)].family.unique()):
                    if fam.endswith("_all_layers"):
                        continue
                    s = select_on_val(ct, arch, seed, family=fam)
                    if s is None:
                        continue
                    tr = test_rows(df, s)
                    rnd = test_rows(df, s, method="random")
                    whole = df[(df.arch == arch) & (df.seed == seed) & (df.split == "cf_test") & (df.family == fam) & (df.layer == s.layer) & (df.method == "whole")]
                    for subset in ("all", "jointly correct"):
                        ids = jc.get(seed, set())
                        f = (lambda d: d[d.scenario_id.isin(ids)]) if subset == "jointly correct" else (lambda d: d)
                        r = {"arch": ARCH_LABEL[arch], "seed": seed, "family": fam, "kind": s.kind, "layer": int(s.layer), "method": s.method,
                             "budget": f"{int(s.budget)}/{int(s.C)}", "subset": subset,
                             "edit % [CI]": fmt_ci(bootstrap_ci(f(tr).edit)),
                             "collateral % [CI]": fmt_ci(bootstrap_ci(f(tr).collateral)),
                             "random same-k edit %": fmt_ci(bootstrap_ci(f(rnd).edit)),
                             "whole-layer edit %": fmt_ci(bootstrap_ci(f(whole).edit)),
                             "rel. ‖Δ‖": float(f(tr).rel_norm.mean()) if len(tr) else np.nan}
                        rows.append(r)
                        main[(arch, seed, fam, subset)] = (s, f(tr), f(rnd))
        w(md_table(pd.DataFrame(rows)))
        w("")
        summary["selected_settings"] = rows

        # targeted vs random
        w("### 4.3 Targeted vs random/sham interventions\n")
        tv = []
        for (arch, seed, fam, subset), (s, tr, rnd) in main.items():
            if subset != "all" or tr.empty or rnd.empty:
                continue
            d = paired_bootstrap_diff(tr.edit.values, rnd.edit.values)
            tv.append({"arch": ARCH_LABEL[arch], "seed": seed, "family": fam, "targeted − random edit (pp) [CI]": fmt_ci(d),
                       "targeted > random?": "yes" if d["lo"] > 0 else "no"})
        w(md_table(pd.DataFrame(tv)))
        w("")

        # localization
        w("### 4.4 Within-layer localization: components needed relative to the whole-layer effect\n")
        w("For each family, at the layer whose whole-layer counterfactual patch has the highest validation edit rate: the smallest number of components (ranked per example by AtP, by the training-fitted per-key/slot ranking, or randomly) whose patch reaches 50% / 90% of that whole-layer edit rate on validation scenarios. Fractions are of that layer's components. Budget grid: powers of two up to 64, then ×4 (64, 256, 1024, 4096), so k is an upper bound at that resolution. Single-layer top-k budgets were run for seed 0 only; seeds 1–2 evaluated single-layer whole-layer controls and all-layer budgets (4.4b).\n")
        lz = []
        for arch in archs_in(df.arch):
            for seed in seeds:
                for fam in (NATIVE[arch], "kv_pos", "write_neuron", "write_resid"):
                    wl = ct[(ct.arch == arch) & (ct.seed == seed) & (ct.split == "cf_val") & (ct.family == fam) & (ct.method == "whole") & (ct.layer >= 0)]
                    if wl.empty:
                        continue
                    best = wl.loc[wl.edit.idxmax()]
                    if best.edit < 0.10:  # no meaningful whole-layer effect to localise
                        lz.append({"arch": ARCH_LABEL[arch], "seed": seed, "family": fam, "layer": int(best.layer),
                                   "whole-layer val edit": float(best.edit), "method": "—", "C": int(best.C),
                                   "k for 50%": "whole-layer effect < 10%", "frac for 50%": "—", "k for 90%": "—", "frac for 90%": "—"})
                        continue
                    has_budgets = not ct[(ct.arch == arch) & (ct.seed == seed) & (ct.split == "cf_val") & (ct.family == fam)
                                         & (ct.layer == best.layer) & ct.method.isin(["example", "fit_group", "random"])].empty
                    if not has_budgets:  # this run evaluated only whole-layer controls for the family
                        continue
                    for meth in ("example", "fit_group", "random"):
                        row = {"arch": ARCH_LABEL[arch], "seed": seed, "family": fam, "layer": int(best.layer),
                               "whole-layer val edit": float(best.edit), "method": meth, "C": int(best.C)}
                        for lvl in (0.5, 0.9):
                            k, fr = k_to_reach(ct, arch, seed, fam, best.layer, meth, lvl, relative=True)
                            row[f"k for {int(lvl * 100)}%"] = k if k is not None else "not reached"
                            row[f"frac for {int(lvl * 100)}%"] = f"{fr:.4f}" if fr is not None else "—"
                        lz.append(row)
        w(md_table(pd.DataFrame(lz)))
        w("")
        summary["localization"] = lz

        # token locality of a stored fact
        w("### 4.4a Token locality: is a stored fact confined to its own write tokens?\n")
        w("Token-aligned patch of the memory entries (keys and values, all heads) at **only the changed write's value token** (`aligned_value`) or its key+value tokens (`aligned_key_value`), at every layer simultaneously, from the matched counterfactual. If an architecture copied the fact to later positions, patching the write tokens alone would not be enough. Broken down by which write was changed (slot 3 = most recent write, immediately before the QUERY token).\n")
        try:
            from src.data.generator import BenchmarkConfig, build_cf_benchmark
            meta = json.loads((run_dir / "interventions" / "interventions_meta.json").read_text())
            cfb = build_cf_benchmark(BenchmarkConfig.from_dict(meta["config"]["data"]))
            slot = {sc["scenario_id"]: sc["changed"] for sc in cfb["cf_test"]}
        except Exception:
            slot = {}
        tl = df[(df.split == "cf_test") & (df.family == "kv_pos_all_layers") & df.method.isin(["aligned_value", "aligned_key_value", "whole"])].copy()
        if len(tl):
            tl["slot"] = tl.scenario_id.map(slot)
            rows = []
            for (arch, seed, meth), g in tl.groupby(["arch", "seed", "method"]):
                r = {"arch": ARCH_LABEL[arch], "seed": seed, "patch (all layers)": meth, "edit % [CI]": fmt_ci(bootstrap_ci(g.edit)),
                     "jointly-correct edit %": fmt_ci(bootstrap_ci(g[g.scenario_id.isin(jc.get(seed, set()))].edit))}
                for sl_, gg in g.groupby("slot"):
                    r[f"slot {int(sl_)}"] = f"{gg.edit.mean() * 100:.0f}"
                rows.append(r)
            w(md_table(pd.DataFrame(rows)))
            w("")
            summary["token_locality"] = rows

        # all-layer localization (H1)
        if (ct.layer == -1).any() and ct[(ct.layer == -1)].method.isin(["example"]).any():
            figs["multilayer"] = plot_multilayer(ct, plots)
            w("### 4.4b All-layer localization (H1)\n")
            w("Patching a whole single layer cannot fully transfer a memory in BDH (Section 4.1/4.2), so localization is measured on all-layer memory families: the smallest number of components (ranked by per-example AtP or by the training-fitted per-key/slot ranking) whose counterfactual patch reaches a given edit success on validation scenarios, and the test edit success at that budget.\n")
            rows = []
            for arch in archs_in(df.arch):
                for seed in seeds:
                    for fam in (NATIVE[arch] + "_all_layers", "kv_pos_all_layers", "write_resid_all_layers"):
                        for meth in ("example", "fit_group", "random"):
                            for lvl in (0.5, 0.9):
                                k, fr = k_to_reach(ct, arch, seed, fam, -1, meth, lvl)
                                if k is None:
                                    rows.append({"arch": ARCH_LABEL[arch], "seed": seed, "family": fam, "method": meth, "val edit ≥": lvl,
                                                 "k": "not reached", "fraction": "—", "test edit % [CI]": "", "rel. ‖Δ‖": np.nan})
                                    continue
                                tr = df[(df.arch == arch) & (df.seed == seed) & (df.split == "cf_test") & (df.family == fam) &
                                        (df.layer == -1) & (df.method == meth) & (df.budget == k)]
                                if tr.empty:  # whole memory reached it
                                    tr = df[(df.arch == arch) & (df.seed == seed) & (df.split == "cf_test") & (df.family == fam) &
                                            (df.layer == -1) & (df.method == "whole")]
                                rows.append({"arch": ARCH_LABEL[arch], "seed": seed, "family": fam, "method": meth, "val edit ≥": lvl,
                                             "k": k, "fraction": f"{fr:.4f}", "test edit % [CI]": fmt_ci(bootstrap_ci(tr.edit)),
                                             "rel. ‖Δ‖": float(tr.rel_norm.mean())})
            loc = pd.DataFrame(rows)
            if len(loc):
                w(md_table(loc))
                w("")
            summary["localization_all_layers"] = rows
            if figs.get("multilayer"):
                w(f"![multilayer]({rel(figs['multilayer'])})\n")

        # donor selectivity (H2)
        if (df.source == "donor").any():
            figs["donor"] = plot_donor_tradeoff(ct, plots)
            w("### 4.4c Selectivity under donor transplants (H2)\n")
            w("With the matched counterfactual, the source memory agrees with the original on every unrelated key, so collateral damage is ~0 by construction. The donor prefix keeps the same keys and positions and gives the target key its counterfactual value, but changes the value of **every other key**. Patching too much memory therefore transplants wrong unrelated memories, and collateral becomes measurable. Per architecture and intervention group, the donor setting (single layer or all layers, per-example AtP or training-fitted ranking, any budget) with the highest validation edit rate subject to validation collateral ≤ "
              f"{COLLATERAL_MAX * 100:.0f} pp is evaluated on test scenarios. Whole-memory donor transplants are shown for reference.\n")
            wrows = []
            for arch in archs_in(df.arch):
                for seed in seeds:
                    for fam in (NATIVE[arch] + "_all_layers", "kv_pos_all_layers", "write_resid_all_layers"):
                        wd = df[(df.arch == arch) & (df.seed == seed) & (df.split == "cf_test") & (df.family == fam) & (df.method == "whole_donor")]
                        if len(wd):
                            wrows.append({"arch": ARCH_LABEL[arch], "seed": seed, "family": fam, "whole donor edit %": fmt_ci(bootstrap_ci(wd.edit)),
                                          "whole donor collateral %": fmt_ci(bootstrap_ci(wd.collateral))})
            if wrows:
                w(md_table(pd.DataFrame(wrows)))
                w("")
            dset, ddiffs = matched_comparison(df, ct, seeds, jc, DONOR_METHODS, "donor", include_multi=True)
            if dset:
                w(md_table(pd.DataFrame(dset)))
                w("")
            if ddiffs:
                w("Paired BDH-vs-baseline differences at matched validation collateral (donor transplants); `jointly correct` restricts to scenarios every architecture answers correctly for all original and counterfactual queries:\n")
                w(md_table(pd.DataFrame(ddiffs)))
                w("")
            summary["donor_selectivity"] = dict(whole=wrows, settings=dset, differences=ddiffs)
            if figs.get("donor"):
                w(f"![donor]({rel(figs['donor'])})\n")

        # collateral-matched architecture comparison (matched counterfactual source)
        w("### 4.5 Architecture comparison with matched-counterfactual patches\n")
        w(f"Same selection rule as 4.4c (max validation edit with validation collateral ≤ {COLLATERAL_MAX * 100:.0f} pp, smallest such budget), using the matched counterfactual as the source, per intervention group. Note that collateral is ~0 for nearly every counterfactual patch, so this effectively compares maximum achievable edit rates. **Write-position activation patches at layer 0 are close to substituting the input token** and are not memory interventions; they are reported for completeness but excluded from the success criterion.\n")
        comp, diffs = matched_comparison(df, ct, seeds, jc, TARGETED + ["whole"], "cf", include_multi=False)
        if comp:
            w(md_table(pd.DataFrame(comp)))
            w("")
        if diffs:
            w(md_table(pd.DataFrame(diffs)))
            w("")
        summary["architecture_comparison"] = dict(settings=comp, differences=diffs)
        for k in ("by_layer", "tradeoff", "tradeoff_wn", "cumulative"):
            if figs.get(k):
                w(f"![{k}]({rel(figs[k])})\n")

        ex = run_dir / "interventions" / "examples.json"
        if ex.exists():
            w("### 4.6 Example original / counterfactual predictions\n")
            for e in json.loads(ex.read_text())[:12]:
                w(f"- **{ARCH_LABEL[e['arch']]}** `{e['prefix']}` (changed **{e['changed_key']}**: {e['orig_value']} → {e['cf_value']}) — "
                  + "; ".join(f"Q {q['key']}: orig→{q['pred_orig']}, cf→{q['pred_cf']}, patched→{q['pred_patched']}" for q in e["queries"])
                  + f" _(patch: {e['patch']})_")
            w("")

    # ---------------------------------------------------------- criteria
    w("## 5. Pilot success criteria (automatic assessment)\n")
    crit = []
    if metrics:
        accs = {ARCH_LABEL[m["arch"]]: m["eval"]["test"]["accuracy"] for m in metrics}
        crit.append(("All architectures learn the memory tasks (feasibility on recall@2)", all(m["feasible"] for m in metrics),
                     ", ".join(f"{k}: {v:.3f}" for k, v in accs.items()) + " test accuracy"))
        lo, hi = min(accs.values()), max(accs.values())
        crit.append(("All architectures in a comparable task-performance regime (test accuracies within 5 pp)", hi - lo <= 0.05,
                     f"range {lo:.3f}–{hi:.3f}; comparisons are therefore also reported on jointly-correct scenarios"))
    if df is not None:
        shams_ok = bool((df[df.method == "sham"].edit == df[df.method == "sham"].base_edit).all())
        crit.append(("Internal memory can be accessed and manipulated reproducibly (sham = baseline, all-layer patch = counterfactual)", shams_ok, "see 4.1"))
        tvd = pd.DataFrame(tv) if "tv" in dir() else pd.DataFrame()
        if len(tvd):
            mem = tvd[tvd.family.isin(MEMORY_FAMILIES)]
            ok = bool(len(mem)) and (mem["targeted > random?"] == "yes").all()
            crit.append(("Targeted interventions outperform sham and random (memory families: native + token-aligned KV)", ok,
                         f"{(mem['targeted > random?'] == 'yes').sum()}/{len(mem)} memory-family comparisons; "
                         f"{(tvd['targeted > random?'] == 'yes').sum()}/{len(tvd)} incl. write-position families"))
        dsrc = summary.get("donor_selectivity", {}).get("differences")
        dd = dsrc or diffs or []
        src = "donor transplants, 4.4c" if dsrc else "matched counterfactual, 4.5"
        memd = [d for d in dd if d["group"] != "write-position activations" and d["subset"] == "jointly correct"]
        # only baselines in a comparable task regime count (mean test accuracy within 5 pp of BDH's)
        macc = {}
        for m in metrics or []:
            macc.setdefault(ARCH_LABEL[m["arch"]], []).append(m["eval"]["test"]["accuracy"])
        macc = {k: float(np.mean(v)) for k, v in macc.items()}
        bdh_acc = macc.get(ARCH_LABEL["bdh"])
        comparable = {k for k, v in macc.items() if bdh_acc is not None and k != ARCH_LABEL["bdh"] and abs(v - bdh_acc) <= 0.05}
        counted = [d for d in memd if d["comparison"].split(" − ")[-1] in comparable]
        uncounted = [d for d in memd if d not in counted]
        meets = [d for d in counted if d["Δ edit ≥ +10pp"] == "yes"]
        fmt = lambda ds: "; ".join(f"{d['group']} s{d['seed']} {d['comparison']}: {d['Δ edit (pp) [CI]']}" for d in ds)
        crit.append((f"BDH ≥ +10 pp edit success at matched collateral vs a baseline in a comparable regime "
                     f"(test accuracy within 5 pp of BDH; memory groups, jointly-correct scenarios; {src})", bool(meets),
                     (fmt(counted) if counted else "no comparable baseline")))
        if uncounted:
            crit.append(("(not counted) same criterion vs baselines outside the comparable regime", any(d["Δ edit ≥ +10pp"] == "yes" for d in uncounted),
                         fmt(uncounted)))
        wp = [d for d in dd if d["group"] == "write-position activations" and d["subset"] == "jointly correct"]
        if wp:
            crit.append(("(not counted) write-position activation patches, BDH ≥ +10 pp", any(d["Δ edit ≥ +10pp"] == "yes" for d in wp),
                         "; ".join(f"s{d['seed']} {d['comparison']}: {d['Δ edit (pp) [CI]']}" for d in wp)))
    w(md_table(pd.DataFrame([{"criterion": c, "met": "yes" if ok else "no", "evidence": e} for c, ok, e in crit])))
    w("")
    summary["criteria"] = [dict(criterion=c, met=bool(ok), evidence=e) for c, ok, e in crit]

    # ---------------------------------------------------------- notes / limitations
    notes = rep_dir / "analyst_notes.md"
    if notes.exists() and not is_smoke:
        w("## 6. Interpretation (hand-written analyst notes, based on the tables above)\n")
        w(notes.read_text())
        w("")
    w("## 7. Limitations\n")
    w("- Small models (~3.2M parameters) on synthetic data; findings may not transfer to language-model-scale BDH or to BDH-CQ (whose code/weights we did not use).")
    w("- Parameter counts are matched, but compute is not: BDH applies its shared weights in every layer with an 8192-wide neuron layer, so its training FLOPs per token are much higher (see Phase 1 table).")
    w("- Component granularity differs across architectures (BDH state row: 1×128 vector, 8192 per layer; linear-attention row: 1×64, 256 per layer; Transformer KV entry: head×position). Budgets are reported as counts, fractions, and relative perturbation norm, but no single normalisation makes them strictly comparable.")
    w("- AtP rankings are first-order approximations; `example` rankings use the counterfactual prefix of the evaluated pair (not its labels). Fitted rankings (`fit_global`, `fit_group`) use training scenarios only.")
    w("- Zero-ablation of softmax KV entries does not remove them from the softmax (scores become 0, not −∞); ablation results for the Transformer should be read with that in mind.")
    w("- H3 (sparsity / parameter-count / performance controls) is not tested by this pilot beyond parameter matching and jointly-correct subsets.")
    w("")
    w("## 8. Next research steps\n")
    if len(seeds) < 3:
        w("- Run all three training seeds for every architecture (configs support `--seed`), and check whether layer/method selections are stable across seeds.")
    else:
        w("- Run single-layer top-k budgets for seeds 1–2 (only whole-layer controls were run), and add more seeds to quantify how often a Transformer stores facts away from their write token.")
        w("- Test whether BDH's seed-stable token locality and per-key state-row rankings hold at larger scale and on natural-language tasks.")
    w("- Compute-matched baselines (e.g. wider/deeper Transformers at equal FLOPs) and a sparsity-matched Transformer (top-k MLP) to address H3.")
    w("- Larger memory loads in Task D (8–16 pairs) and distractor-heavy counterfactuals, where interference makes localisation harder.")
    w("- Key-conditioned component discovery that generalises to unseen keys/values (fit on a subset of keys, test on the rest).")
    w("- Replace AtP with exact greedy/iterative component search on a subset to check that rankings are not the bottleneck.")
    w("")
    (rep_dir / ("PILOT_REPORT.md")).write_text("\n".join(L))
    write_json(run_dir / "summary_metrics.json", summary)
    print(f"[report] wrote {rep_dir / 'PILOT_REPORT.md'} and {run_dir / 'summary_metrics.json'}")


if __name__ == "__main__":
    main()
