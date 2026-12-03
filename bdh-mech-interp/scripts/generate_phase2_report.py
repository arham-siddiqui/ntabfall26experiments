"""Phase 2 report: python -m scripts.generate_phase2_report --run-dir results/phase2/pilot

Every number comes from files under run_dir. Rounds: "dev" (exploratory, development seeds
only) and "confirm" (pre-registered analyses, Section 6 of reports/phase2/PROTOCOL.md).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.discovery_cost import amortized_cost  # noqa: E402
from src.evaluation.reproducibility import pairwise_similarity, spearman  # noqa: E402
from src.evaluation.stats import bootstrap_ci, fmt_ci, paired_bootstrap_diff  # noqa: E402
from src.interpretability.transfer import ROLES  # noqa: E402
from src.utils import ROOT, resolve, write_json  # noqa: E402

LABEL = {"bdh": "BDH", "transformer": "Transformer", "linear_attention": "Linear attn"}
COLOR = {"bdh": "#257de0", "transformer": "#f47230", "linear_attention": "#00b894"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2})


def md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    if df is None or not len(df):
        return "_(no data)_"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                    else ("—" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


def pct(ci):
    """Fraction-valued CI dict -> 'mean [lo, hi]' in percent (fmt_ci scales by 100)."""
    return fmt_ci(ci)


def load_round(rd, rnd, task):
    td = rd / "transfer" / task
    res, costs = [], []
    for p in sorted(td.glob(f"results_{rnd}_*.csv.gz")):
        res.append(pd.read_csv(p))
    for p in sorted(td.glob(f"costs_{rnd}_*.csv")):
        costs.append(pd.read_csv(p))
    disc = {}
    for p in sorted((td / "discovery").glob("*.json")):
        d = json.loads(p.read_text())
        disc[(d["arch"], d["seed"])] = d
    return (pd.concat(res) if res else None), (pd.concat(costs) if costs else None), disc


def mean_ci(x):
    return bootstrap_ci(np.asarray(x, float))


# ------------------------------------------------------------------ sections
def per_target_table(res, disc):
    """Main condition table per target: SE / edit / collateral (mean over sources and draws)."""
    rows = []
    order = ["none", "sham", "whole_donor", "whole_cf", "E1_value_all_layers", "E2_key_value_all_layers",
             "E3_value_upper_half", "E4_write_span_all_layers", "E5_value_next_all_layers", "D_target_greedy", "A_zero_shot",
             "C_random_cells", "D_random_layer_matched", "scrambled_roles", "scrambled_layers"]
    for (arch, t), g in res[res.patch_source != "zero"].groupby(["arch", "target"]):
        for m in order:
            h = g[(g.method == m) & (g.patch_source == ("cf" if m == "whole_cf" else ("orig" if m == "sham" else "donor")))]
            if not len(h):
                continue
            per_sc = h.groupby("scenario_id")[["se", "edit", "collateral", "nt_margin_drop"]].mean()
            rows.append(dict(arch=LABEL[arch], target=t, condition=m, n_cells=float(h.n_cells.mean()),
                             **{"SE % [CI]": pct(mean_ci(per_sc.se)), "edit %": 100 * per_sc.edit.mean(),
                                "collateral %": 100 * per_sc.collateral.mean(), "nt margin drop": per_sc.nt_margin_drop.mean()}))
    return pd.DataFrame(rows)


def transfer_table(res, disc):
    rows = []
    for (arch, t), g in res.groupby(["arch", "target"]):
        d = g[(g.method == "D_target_greedy") & (g.patch_source == "donor")].set_index("scenario_id").se
        for s, h in g[(g.method == "A_zero_shot") & (g.patch_source == "donor")].groupby("source_seed"):
            a = h.set_index("scenario_id").se.reindex(d.index)
            present = set(g.method)
            hs = {k: v for k, v in disc[(arch, int(s))]["heuristic_disc_se"].items() if k in present}
            estar = max(hs, key=hs.get)
            e = g[(g.method == estar) & (g.patch_source == "donor")].set_index("scenario_id").se.reindex(d.index)
            gap = paired_bootstrap_diff(d.values, a.values)
            ae = paired_bootstrap_diff(a.values, e.values)
            sd, sa = d.mean(), a.mean()
            rows.append(dict(arch=LABEL[arch], target=t, source=int(s),
                             source_rule=json.dumps(disc[(arch, int(s))]["rule"]["cells"]),
                             target_rule=json.dumps(disc[(arch, int(t))]["rule"]["cells"]),
                             **{"SE_D %": 100 * sd, "SE_A %": 100 * sa, "gap D−A (pp) [CI]": pct(gap),
                                "TE = A/D": (sa / sd) if sd >= 0.2 else float("nan"),
                                "E* (source-selected)": estar, "SE_E* %": 100 * e.mean(), "A − E* (pp) [CI]": pct(ae)}))
    return pd.DataFrame(rows)


def calibration(res, costs, disc):
    """SE vs budget for I and J (mean over subsets and sources) + budgets to reach 80/90/95% of SE_D."""
    curves, reach = [], []
    for (arch, t), g in res[res.patch_source == "donor"].groupby(["arch", "target"]):
        sd = g[g.method == "D_target_greedy"].se.mean()
        for m in ("I_source_init", "J_target_only"):
            h = g[g.method == m]
            for b, hb in h.groupby("budget"):
                se = hb.groupby(["source_seed", "rep"]).se.mean()
                c = costs[(costs.arch == arch) & (costs.target == t) & (costs.method == m) & (costs.budget == b)]
                curves.append(dict(arch=arch, target=t, method=m, budget=int(b), se=se.mean(), se_min=se.min(), se_max=se.max(),
                                   interventions=c.interventions.mean(), fwd=c.forward_passes.mean(), bwd=c.backward_passes.mean(),
                                   rows=(c.forward_rows + c.backward_rows).mean(),
                                   flops=c.est_flops.mean(), seconds=c.seconds.mean(), SE_D=sd))
        cv = pd.DataFrame([c for c in curves if c["arch"] == arch and c["target"] == t])
        a = g[g.method == "A_zero_shot"].se.mean()
        for frac in (0.8, 0.9, 0.95):
            r = dict(arch=LABEL[arch], target=t, level=f"{int(frac * 100)}% of SE_D", SE_D=100 * sd,
                     zero_shot_A=("yes" if a >= frac * sd else "no"))
            for m in ("I_source_init", "J_target_only"):
                hit = cv[(cv.method == m) & (cv.se >= frac * sd)].sort_values("budget")
                if len(hit):
                    h = hit.iloc[0]
                    r[f"{m[:1]}: budget"] = int(h.budget)
                    r[f"{m[:1]}: GFLOPs"] = round(h.flops / 1e9, 1)
                    r[f"{m[:1]}: rows"] = int(round(h.rows))
                else:
                    r[f"{m[:1]}: budget"] = "not reached"
                    r[f"{m[:1]}: GFLOPs"] = "—"
                    r[f"{m[:1]}: rows"] = "—"
            reach.append(r)
    return pd.DataFrame(curves), pd.DataFrame(reach)


def plot_calibration(curves, res, path, title):
    archs = list(dict.fromkeys(curves.arch))
    targets = {a: sorted(curves[curves.arch == a].target.unique()) for a in archs}
    n = max(len(v) for v in targets.values())
    fig, axes = plt.subplots(len(archs), n, figsize=(3.4 * n, 2.8 * len(archs)), squeeze=False)
    for i, a in enumerate(archs):
        for j, t in enumerate(targets[a]):
            ax = axes[i][j]
            c = curves[(curves.arch == a) & (curves.target == t)]
            g = res[(res.arch == a) & (res.target == t) & (res.patch_source == "donor")]
            for m, ls, lab in (("I_source_init", "-", "I: source-initialised"), ("J_target_only", "--", "J: target-only")):
                h = c[c.method == m].sort_values("budget")
                ax.plot(h.budget, 100 * h.se, ls, color=COLOR[a], marker="o", ms=4, label=lab)
                ax.fill_between(h.budget, 100 * h.se_min, 100 * h.se_max, color=COLOR[a], alpha=0.12, lw=0)
            for m, ls, lab in (("D_target_greedy", ":", "D: full target discovery"), ("A_zero_shot", "-.", "A: zero-shot source rule"),
                               ("E1_value_all_layers", (0, (1, 3)), "E1: value token, all layers")):
                ax.axhline(100 * g[g.method == m].se.mean(), color="0.3", ls=ls, lw=1.2, label=lab)
            ax.set_xscale("log")
            bs = sorted(c.budget.unique())
            ax.set_xticks(bs, [str(b) for b in bs])
            ax.minorticks_off()
            ax.set_ylim(-3, 103)
            ax.set_title(f"{LABEL[a]} target seed {t}", fontsize=9)
            ax.set_xlabel("target calibration scenarios (b)")
            if j == 0:
                ax.set_ylabel("selective edit success %")
        for j in range(len(targets[a]), n):
            axes[i][j].axis("off")
    axes[0][0].legend(fontsize=7, loc="lower right", frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_transfer_matrix(tt, path, title):
    archs = list(dict.fromkeys(tt.arch))
    fig, axes = plt.subplots(1, len(archs), figsize=(3.6 * len(archs), 3.0), squeeze=False)
    for i, a in enumerate(archs):
        h = tt[tt.arch == a]
        src, tgt = sorted(h.source.unique()), sorted(h.target.unique())
        M = np.full((len(src), len(tgt) + 1), np.nan)
        for _, r in h.iterrows():
            M[src.index(r.source), tgt.index(r.target)] = r["SE_A %"]
        for t in tgt:
            M[:, -1] = np.nan
        ax = axes[0][i]
        im = ax.imshow(M[:, :-1], vmin=0, vmax=100, cmap="Blues")
        for (y, x), v in np.ndenumerate(M[:, :-1]):
            if np.isfinite(v):
                ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "black")
        ax.set_xticks(range(len(tgt)), [f"t{t}\n(D {h[h.target == t]['SE_D %'].iloc[0]:.0f})" for t in tgt])
        ax.set_yticks(range(len(src)), [f"s{s}" for s in src])
        ax.set_title(f"{a if a not in LABEL.values() else a}: zero-shot SE %", fontsize=9)
        ax.grid(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="selective edit success %")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_signatures(sigs, path, title):
    models = sorted(sigs, key=lambda k: (k[0], k[1]))
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(1.7 * n + 1, 3.6), squeeze=False)
    for i, k in enumerate(models):
        s = sigs[k]
        L = s["n_layer"]
        M = np.full((len(ROLES), L), np.nan)
        for key, v in s["cells"].items():
            r, l = key.split("|")
            M[ROLES.index(r), int(l)] = v["norm_effect"]
        ax = axes[0][i]
        ax.imshow(np.clip(M, 0, 1), vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_title(f"{LABEL[k[0]]} s{k[1]}", fontsize=8)
        ax.set_xticks(range(L), [str(l) for l in range(L)], fontsize=7)
        ax.set_yticks(range(len(ROLES)), ROLES if i == 0 else [""] * len(ROLES), fontsize=7)
        ax.set_xlabel("layer", fontsize=7)
        ax.grid(False)
    fig.suptitle(title + " (normalised single-cell Δlog-odds, clipped to [0, 1])", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_profiles(sigs, path, title):
    kinds = [("write_resid", "write: residual at value token"), ("state", "state: whole native memory"),
             ("read", "read: query read-out (sufficiency)"), ("read_ablation", "read: zero-ablation (necessity)")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.8))
    for ax, (k, lab) in zip(axes, kinds):
        for (a, s), sig in sorted(sigs.items()):
            L = sig["n_layer"]
            x = (np.arange(L) + 0.5) / L
            ax.plot(x, 100 * np.array(sig[k]), color=COLOR[a], marker="o", ms=3, alpha=0.85,
                    label=LABEL[a] if s == min(ss for aa, ss in sigs if aa == a) else None)
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("normalised depth")
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("% of scenarios")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_amortized(cost_rows, path, title):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for r in cost_rows:
        ax.plot(range(1, len(r["curve"]) + 1), r["curve"], color=COLOR[r["arch"]], ls=r["ls"], marker="o", ms=3, label=r["label"])
    ax.set_xlabel("number of target models interpreted (M)")
    ax.set_ylabel("cumulative interventions + passes")
    ax.set_yscale("log")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_edit_collateral(res, path, title):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    marks = {"A_zero_shot": "o", "D_target_greedy": "s", "E1_value_all_layers": "^", "E2_key_value_all_layers": "v",
             "C_random_cells": "x", "scrambled_roles": "+", "scrambled_layers": "1", "whole_donor": "D", "I_source_init": "P", "J_target_only": "*"}
    for (a, m), g in res[(res.patch_source == "donor") & res.method.isin(marks)].groupby(["arch", "method"]):
        per = g.groupby(["target", "source_seed"])[["edit", "collateral"]].mean()
        ax.scatter(100 * per.collateral, 100 * per.edit, marker=marks[m], color=COLOR[a], s=26, alpha=0.8,
                   label=f"{LABEL[a]}: {m}")
    ax.set_xlabel("collateral damage % (non-target keys lost)")
    ax.set_ylabel("target edit %")
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="lower right")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/phase2/pilot")
    a = ap.parse_args()
    rd = resolve(a.run_dir)
    pdir = rd / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    is_pilot = rd.resolve() == resolve("results/phase2/pilot").resolve()
    rep_path = (ROOT / "reports/phase2/PILOT_REPORT.md") if is_pilot else (rd / "report" / "PILOT_REPORT.md")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rel = lambda p: str(p.relative_to(ROOT)) if is_pilot else str(p)
    img = lambda p: (f"../../{rel(p)}" if is_pilot else str(p))
    cfgs = {r: json.loads((rd / f"config_{r}.json").read_text()) for r in ("dev", "confirm") if (rd / f"config_{r}.json").exists()}
    cfg = (cfgs.get("confirm") or cfgs.get("dev"))["config"]
    L = []
    w = L.append
    summary: dict = {}
    w("# Phase 2 Pilot Report: Cross-Seed Transfer of Causal Memory Localization\n")
    w(f"_Auto-generated by `scripts/generate_phase2_report.py` on {dt.datetime.now().isoformat(timespec='seconds')} from `{a.run_dir}`. "
      "Protocol: `reports/phase2/PROTOCOL.md`. Every number is read from executed runs in that directory._\n")
    rounds = [r for r in ("dev", "confirm") if r in cfgs]
    w("**Rounds present:** " + ", ".join(f"`{r}` ({'exploratory, development seeds ' + str(cfg['dev_seeds']) if r == 'dev' else 'pre-registered confirmation targets ' + str(cfg['confirm_seeds'])})" for r in rounds) + "\n")
    if "confirm" not in rounds:
        w("> **The confirmation round has not been run.** Every result below is exploratory (development seeds that were already inspected in Phase 1) and cannot confirm any hypothesis.\n")

    # audit
    w("## 1. Audit (Phase 0)\n")
    for r in rounds:
        p = rd / f"audit_{r}.json"
        if not p.exists():
            continue
        au = json.loads(p.read_text())
        w(f"Round `{r}`: git `{au['git_commit'][:10]}`, torch {au['torch']}, device `{au['device']}`. "
          + ", ".join(f"split hash {k[11:]} `{v[:12]}`" for k, v in au.items() if k.startswith("split_hash_")) + "\n")
        df = pd.DataFrame(au["models"])[["arch", "seed", "params", "recorded_test_acc", "recomputed_test_acc", "eligible", "reload_max_abs_diff", "sham_max_abs_d_logodds",
                                         "whole_cf_vs_cf_run_max_abs_logit", "future_token_max_abs_logit", "passed"]]
        df["arch"] = df.arch.map(LABEL)
        w(md(df, "{:.3g}"))
        w("")
        summary[f"audit_{r}"] = au["models"]

    for task in [t["name"] for t in cfg["tasks"]]:
        w(f"## Task {task}\n")
        # replication
        rep = []
        for p in sorted((rd / "replicate").glob("*.csv.gz")):
            if task != cfg["tasks"][0]["name"]:
                break
            d = pd.read_csv(p)
            d = d[(d.split == "cf_test") & (d.method == "aligned_value")]
            rep.append(dict(arch=LABEL[d.arch.iloc[0]], seed=int(d.seed.iloc[0]),
                            round="confirm" if int(d.seed.iloc[0]) in cfg["confirm_seeds"] else "dev (Phase-1 seed)",
                            **{"value-token all-layer patch edit % [CI]": pct(mean_ci(d.edit))}))
        if rep:
            w("### R1. Replication of the Phase-1 token-locality measurement\n")
            w("Exact re-run of Phase-1 Section 4.4a (`kv_pos_all_layers` / `aligned_value`, matched-cf source, Phase-1 cf_test, 4 pairs). "
              "Pre-registered prediction for fresh BDH seeds: ≥ 95%.\n")
            w(md(pd.DataFrame(rep).sort_values(["arch", "seed"])))
            w("")
            summary[f"replication_{task}"] = rep
        # signatures / reproducibility
        sigs = {}
        for p in sorted((rd / "signatures").glob(f"{task}_*.json")):
            s = json.loads(p.read_text())
            sigs[(s["arch"], s["seed"])] = s
        if sigs:
            w("### H1. Cross-seed reproducibility of causal signatures\n")
            ps = pairwise_similarity(sigs, set(cfg["confirm_seeds"]))
            w("Pairwise similarity between models of the same architecture. `cells spearman` (pre-specified primary) and `cells pearson` (secondary, dev-informed; Protocol Section 10): correlation of normalised single (role, layer) cell effects. "
              "Profiles: cosine similarity of per-layer write / state / read effects. `involves confirm` marks pairs that include a confirmation model.\n")
            w(md(ps))
            w("")
            agg = ps.groupby(["arch", "involves confirm"])[[c for c in ps.columns if c.startswith(("cells", "write", "state", "read"))]].mean().reset_index()
            w("Means:\n")
            w(md(agg))
            w("")
            summary[f"reproducibility_{task}"] = ps.to_dict("records")
            f2 = pdir / f"fig2_signatures_{task}.png"
            plot_signatures(sigs, f2, f"Fig. 2 ({task}): token-role causal signatures")
            f9 = pdir / f"fig9_write_state_read_{task}.png"
            plot_profiles(sigs, f9, f"Fig. 9 ({task}): write / state / read locality by normalised depth")
            w(f"![signatures]({img(f2)})\n\n![profiles]({img(f9)})\n")

        for r in rounds:
            res, costs, disc = load_round(rd, r, task)
            if res is None:
                continue
            tag = "exploratory" if r == "dev" else "confirmation"
            w(f"### Transfer — round `{r}` ({tag})\n")
            # discovered rules + noise floor
            drows = []
            for (arch, s), d in sorted(disc.items()):
                c = d["cost"]["source_discovery"]
                drows.append(dict(arch=LABEL[arch], seed=s, rule=json.dumps(d["rule"]["cells"]), n_cells=len(d["rule"]["cells"]),
                                  disc_SE=d["trace"][-1]["se"], boot_jaccard_to_full=float(np.mean(d["bootstrap_jaccard_to_full"])) if d["bootstrap_jaccard_to_full"] else float("nan"),
                                  atp_vs_exact_spearman=spearman([v["atp"] for v in d["atp_validation"]], [v["exact_d_logodds"] for v in d["atp_validation"]]),
                                  interventions=c["interventions"], fwd=c["forward_passes"], seconds=c["seconds"]))
            dd = pd.DataFrame(drows)
            w("**Discovered rules (greedy, disc split) per model**, with the within-seed bootstrap noise floor (mean Jaccard of bootstrap-resample rules to the full rule) "
              "and AtP validity (Spearman of AtP cell scores vs exact single-cell donor Δlog-odds):\n")
            w(md(dd))
            w("")
            pv = [dict(arch=LABEL[a], seed=s, exact_rule=json.dumps(d["prefilter_validation"]["exact_rule"]),
                       exact_SE=d["prefilter_validation"]["exact_se"], prefilter_SE=d["prefilter_validation"]["prefilter_se"],
                       jaccard=d["prefilter_validation"]["jaccard"], exact_seconds=d["prefilter_validation"]["seconds"])
                  for (a, s), d in sorted(disc.items()) if "prefilter_validation" in d]
            if pv:
                w("**Greedy prefilter check (amendment, Section 10):** full exact greedy vs the prefiltered greedy used above (same disc split):\n")
                w(md(pd.DataFrame(pv)))
                w("")
            cross = []
            for arch in dd.arch.unique():
                ks = [k for k in disc if LABEL[k[0]] == arch]
                for i in range(len(ks)):
                    for j in range(i + 1, len(ks)):
                        A, B = set(map(tuple, disc[ks[i]]["rule"]["cells"])), set(map(tuple, disc[ks[j]]["rule"]["cells"]))
                        cross.append(dict(arch=arch, pair=f"{ks[i][1]}–{ks[j][1]}", jaccard=len(A & B) / max(1, len(A | B))))
            if cross:
                cj = pd.DataFrame(cross)
                w("Cross-seed Jaccard of independently discovered rules (compare with the bootstrap floor above): "
                  + "; ".join(f"{a}: mean {g.jaccard.mean():.2f} over {len(g)} pairs" for a, g in cj.groupby("arch")) + "\n")
            pt = per_target_table(res, disc)
            w("**Conditions on each target (confirm split, donor source unless noted; SE = selective edit success).** "
              "E5_value_next_all_layers is a dev-informed heuristic added before freezing (Protocol Section 10):\n")
            w(md(pt))
            w("")
            tt = transfer_table(res, disc)
            w("**Zero-shot transfer (regime A) vs full target discovery (D) and the source-selected heuristic (E*)** — paired scenario bootstrap:\n")
            w(md(tt.drop(columns=["source_rule", "target_rule"])))
            w("")
            arch_sum = tt.groupby("arch").agg(**{"mean SE_D %": ("SE_D %", "mean"), "mean SE_A %": ("SE_A %", "mean"),
                                                "mean SE_E* %": ("SE_E* %", "mean"), "n pairs": ("target", "size")}).reset_index()
            arch_sum["mean gap D−A (pp)"] = arch_sum["mean SE_D %"] - arch_sum["mean SE_A %"]
            arch_sum["mean A−E* (pp)"] = arch_sum["mean SE_A %"] - arch_sum["mean SE_E* %"]
            w("Per-architecture means (descriptive; the unit is the target model):\n")
            w(md(arch_sum))
            w("")
            summary[f"transfer_{task}_{r}"] = dict(pairs=tt.to_dict("records"), arch=arch_sum.to_dict("records"), conditions=pt.to_dict("records"))
            f3 = pdir / f"fig3_transfer_matrix_{task}_{r}.png"
            plot_transfer_matrix(tt.assign(arch=tt.arch), f3, f"Fig. 3 ({task}, {r}): source → target zero-shot transfer")
            w(f"![transfer]({img(f3)})\n")
            # calibration
            if costs is not None:
                curves, reach = calibration(res, costs, disc)
                w("**Few-shot calibration (Fig. 4, primary figure).** Mean SE over calibration subsets (and sources for I); budgets needed to reach a fraction of the "
                  "target-specific reference SE_D, with the counted target-adaptation computations at that budget:\n")
                w(md(reach))
                w("")
                summary[f"calibration_{task}_{r}"] = dict(curves=curves.to_dict("records"), reach=reach.to_dict("records"))
                f4 = pdir / f"fig4_calibration_{task}_{r}.png"
                plot_calibration(curves, res, f4, f"Fig. 4 ({task}, {r}): selective edit success vs target calibration budget")
                w(f"![calibration]({img(f4)})\n")
                # amortised discovery cost (Fig. 6)
                crow = []
                for arch in sorted(res.arch.unique()):
                    dk = [d for k, d in disc.items() if k[0] == arch]
                    per_full = np.mean([d["cost"]["source_discovery"]["interventions"] + d["cost"]["source_discovery"]["forward_passes"] for d in dk])
                    nt = len(res[res.arch == arch].target.unique())
                    M = max(nt, 10)
                    crow.append(dict(arch=arch, ls=":", label=f"{LABEL[arch]}: independent discovery (D) per model", curve=amortized_cost(0, [per_full] * M)))
                    crow.append(dict(arch=arch, ls="-", label=f"{LABEL[arch]}: one source discovery + zero-shot (A)", curve=amortized_cost(per_full, [0.0] * M)))
                    cJ = curves[(curves.arch == arch) & (curves.method == "J_target_only") & (curves.budget == 25)]
                    if len(cJ):
                        cj = float((cJ.interventions + cJ.fwd + cJ.bwd).mean())
                        crow.append(dict(arch=arch, ls="--", label=f"{LABEL[arch]}: target-only J (b=25) per model", curve=amortized_cost(0, [cj] * M)))
                f6 = pdir / f"fig6_amortized_{task}_{r}.png"
                for c in crow:  # zero-shot curve is flat after the source cost; add 1 to plot on log scale
                    c["curve"] = [v + 1 for v in c["curve"]]
                plot_amortized(crow, f6, f"Fig. 6 ({task}, {r}): amortised discovery cost (counted, excl. evaluation)")
                w(f"![amortised]({img(f6)})\n")
            f5 = pdir / f"fig5_edit_collateral_{task}_{r}.png"
            plot_edit_collateral(res, f5, f"Fig. 5 ({task}, {r}): target edit vs collateral (per target × source)")
            w(f"![edit-collateral]({img(f5)})\n")
            # necessity
            z = res[res.patch_source == "zero"]
            nec = z.groupby(["arch", "target", "method"]).agg(**{"Δlog-odds": ("d_logodds", "mean"), "collateral %": ("collateral", "mean")}).reset_index()
            nec["collateral %"] *= 100
            if len(nec):
                nec["arch"] = nec.arch.map(LABEL)
                w("**Necessity (zero-ablation of the rule's cells; Δlog-odds of counterfactual vs original value on the target query, "
                  "collateral on other keys).** Absence of a large effect does not imply irrelevance (redundancy).\n")
                w(md(nec))
                w("")

    if "confirm" in rounds:
        w("## Pre-registered decision rules (PROTOCOL Section 7)\n")
        w(decision_rules(summary, cfg))
    w("## Executed / failed / planned\n")
    w("- **Executed:** see the rounds listed at the top. Failed or ineligible models are listed in the audit tables.")
    w("- **Planned, not executed:** everything in PROTOCOL Section 9 (activation alignment, native-component index transfer, state-only localization, "
      "≥10 confirmation seeds, repaired linear attention, extended benchmark, architectural ablations, natural-language tasks).")
    notes = ROOT / "reports/phase2/analyst_notes.md"
    if notes.exists():
        w("\n## Analyst notes (hand-written)\n")
        w(notes.read_text())
    rep_path.write_text("\n".join(L) + "\n")
    write_json(rd / "summary_metrics.json", summary)
    print(f"[phase2 report] wrote {rep_path}")


def decision_rules(summary, cfg) -> str:
    out = []
    t = cfg["tasks"][0]["name"]
    tr = summary.get(f"transfer_{t}_confirm")
    if not tr:
        return "_(confirmation transfer results missing)_\n"
    pairs = pd.DataFrame(tr["pairs"])
    pairs["gap"] = pairs["SE_D %"] - pairs["SE_A %"]
    per_t = pairs.groupby(["arch", "target"]).gap.mean().reset_index()
    g_b = per_t[per_t.arch == "BDH"]
    g_t = per_t[per_t.arch == "Transformer"]
    if len(g_b) and len(g_t):
        A = (g_t.gap.mean() - g_b.gap.mean() >= 10) and bool((g_b.gap < g_t.gap.mean()).all())
        out.append(f"- **A (zero-shot transfer gap ≥ 10 pp smaller for BDH):** {'MET' if A else 'NOT MET'} — mean gap BDH {g_b.gap.mean():.1f} pp, "
                   f"Transformer {g_t.gap.mean():.1f} pp (per target: " + ", ".join(f"{r.arch} t{r.target} {r.gap:.1f}" for r in per_t.itertuples()) + ").")
    cal = summary.get(f"calibration_{t}_confirm")
    if cal:
        reach = pd.DataFrame(cal["reach"])
        r90 = reach[reach.level == "90% of SE_D"]
        out.append("- **B (≤ ½ target-adaptation FLOPs at 90% of SE_D):** per target: " + "; ".join(
            f"{r['arch']} t{r['target']}: A zero-shot reaches={r['zero_shot_A']}, I budget={r['I: budget']} ({r['I: GFLOPs']} GFLOPs), J budget={r['J: budget']} ({r['J: GFLOPs']} GFLOPs)"
            for _, r in r90.iterrows()) + ". Assessed in the analyst notes using the best of A / I / J per architecture.")
    arch = pd.DataFrame(tr["arch"])
    for _, r in arch.iterrows():
        if min(r["mean SE_D %"], r["mean SE_A %"], r["mean SE_E* %"]) >= 98:
            out.append(f"- **Ceiling ({r['arch']}):** SE_D, SE_A and SE_E* are all ≥ 98%, so this task cannot separate source knowledge "
                       "from a model-free heuristic for this architecture (Protocol Section 7). A/B outcomes involving it are reported as uninformative about learned-mechanism transfer.")
    out.append("- **Heuristic check (A − E*):** " + "; ".join(f"{r['arch']}: {r['mean A−E* (pp)']:.1f} pp" for _, r in arch.iterrows())
               + ". Within 2 pp means the transfer reflects predictable architectural structure rather than learned source knowledge.")
    rep = summary.get(f"replication_{t}")
    if rep:
        out.append("- **R1 replication (BDH ≥ 95% on every fresh seed):** " + "; ".join(f"{r['arch']} s{r['seed']}: {r['value-token all-layer patch edit % [CI]']}"
                                                                         for r in rep if r["round"] == "confirm"))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
