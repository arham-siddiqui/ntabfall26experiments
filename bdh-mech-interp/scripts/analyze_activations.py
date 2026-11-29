"""Phase 3 representation analysis for every trained run listed in the pilot config.

python -m scripts.analyze_activations --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd

from src.data.generator import BenchmarkConfig, build_cf_benchmark, generate_cf_split
from src.interpretability.representations import (
    anova_rank, extract, fit_probe, participation_ratio, probe_acc, selectivity, sites_for, sparsity_stats,
)
from src.training.trainer import load_model_from_run
from src.utils import get_device, load_config, parse_overrides, resolve, set_seed, write_json

PROBES = [  # (point, label, n_classes key in gen cfg)
    ("value_pos", "key", "n_keys"),
    ("value_pos", "value", "n_values"),
    ("query_tok", "slot0_value", "n_values"),
    ("query_tok", "last_value", "n_values"),
    ("query_pos", "answer", "n_values"),
    ("query_pos", "qkey", "n_keys"),
]
TOPK_PROBES = {("value_pos", "key"), ("query_pos", "answer"), ("value_pos", "value")}


def eval_sets(bcfg: BenchmarkConfig, acfg: dict):
    cf = build_cf_benchmark(bcfg)
    rng = np.random.default_rng(bcfg.seed + 20_000)
    seen = {tuple(s["prefix_orig"]) + (-1,) + tuple(s["prefix_cf"]) for v in cf.values() for s in v}
    sets = {
        "train": cf["cf_train"][: acfg.get("n_train_scenarios", 1000)],
        "test": cf["cf_test"][: acfg.get("n_test_scenarios", 300)],
        # context / load transfer: 8 stored pairs with distractors (never used to fit probes)
        "transfer_load8": generate_cf_split(rng, bcfg.gen, acfg.get("n_transfer", 300), [8], [2], seen),
    }
    # unseen (key, value) combinations: generator without the holdout; rows filtered later
    g2 = copy.deepcopy(bcfg.gen)
    g2.kv_holdout_mod = 0
    sets["combo"] = generate_cf_split(rng, g2, acfg.get("n_transfer", 300), [4], [0], seen)
    return sets


def positional_baseline(lab_tr, lab_te, toks_tr, toks_te, ytr, yte, n_classes, device):
    """Probe on one-hot(position) + one-hot(token at that position): no contextual information."""
    def feats(pos, tok):
        P, Tk = 128, 64
        x = np.zeros((len(pos), P + Tk), dtype=np.float32)
        x[np.arange(len(pos)), np.minimum(pos, P - 1)] = 1
        x[np.arange(len(pos)), P + tok] = 1
        return x
    p = fit_probe(feats(*lab_tr), ytr, n_classes, device)
    return probe_acc(p, feats(*lab_te), yte, device)


def analyze_run(run_dir, arch, seed, sets, bcfg, acfg, device, log=print):
    model, cfg, _ = load_model_from_run(run_dir, device)
    set_seed(0)
    gen = bcfg.gen
    t0 = time.time()
    F = {k: extract(model, v, gen, device) for k, v in sets.items()}
    log(f"[analyze] {arch} seed{seed}: extracted features in {time.time() - t0:.1f}s")
    groups = sites_for(model)
    rows, desc = [], []
    combo_lab = F["combo"][1]["value_pos"]
    combo_unseen = (combo_lab["key"] + combo_lab["value"]) % max(1, bcfg.gen.kv_holdout_mod or 5) == 0
    rng = np.random.default_rng(0)
    for g, names in groups.items():
        for layer, name in enumerate(names):
            lay = layer - 1 if g == "resid" else layer  # resid list starts with the embedding (-1)
            ftr, ltr = F["train"][0][name], F["train"][1]
            # descriptive statistics on training scenarios
            for point in ("value_pos", "query_pos"):
                x = ftr[point]
                d = dict(arch=arch, seed=seed, group=g, site=name, layer=lay, point=point, **sparsity_stats(x))
                if point == "value_pos":
                    d["participation_ratio"] = participation_ratio(x)
                    for lab, nk in (("value", gen.n_values), ("key", gen.n_keys)):
                        s = selectivity(x, ltr["value_pos"][lab], nk)
                        d.update({f"sel_{lab}_{k}": v for k, v in s.items()})
                desc.append(d)
            for point, lab, ncls in PROBES:
                nc = getattr(gen, ncls)
                xtr, ytr = ftr[point], ltr[point][lab]
                p = fit_probe(xtr, ytr, nc, device, steps=acfg.get("probe_steps", 300))
                for split in ("test", "transfer_load8", "combo"):
                    xs, ys = F[split][0][name][point], F[split][1][point][lab]
                    if split == "combo":
                        if point != "value_pos":
                            continue
                        xs, ys = xs[combo_unseen], ys[combo_unseen]
                    rows.append(dict(arch=arch, seed=seed, group=g, site=name, layer=lay, point=point, target=lab,
                                     selection="all", k=xtr.shape[1], split=split, acc=probe_acc(p, xs, ys, device),
                                     train_acc=probe_acc(p, xtr, ytr, device) if split == "test" else np.nan))
                if (point, lab) in TOPK_PROBES and (g != "resid" or acfg.get("topk_resid", True)):
                    xte, yte = F["test"][0][name][point], F["test"][1][point][lab]
                    order = anova_rank(xtr, ytr, nc)
                    for k in acfg.get("topk", [1, 4, 16, 64, 256]):
                        if k >= xtr.shape[1]:
                            continue
                        sel = order[:k]
                        pk = fit_probe(xtr[:, sel], ytr, nc, device, steps=acfg.get("probe_steps", 300))
                        rows.append(dict(arch=arch, seed=seed, group=g, site=name, layer=lay, point=point, target=lab,
                                         selection="anova", k=k, split="test", acc=probe_acc(pk, xte[:, sel], yte, device)))
                        accs = []
                        for _ in range(acfg.get("n_random_subsets", 3)):
                            rs = rng.choice(xtr.shape[1], k, replace=False)
                            pr = fit_probe(xtr[:, rs], ytr, nc, device, steps=acfg.get("probe_steps", 300))
                            accs.append(probe_acc(pr, xte[:, rs], yte, device))
                        rows.append(dict(arch=arch, seed=seed, group=g, site=name, layer=lay, point=point, target=lab,
                                         selection="random", k=k, split="test", acc=float(np.mean(accs))))
        log(f"[analyze] {arch} seed{seed}: {g} done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), pd.DataFrame(desc)


def baselines(sets, bcfg, device):
    """Architecture-independent baselines: majority class and position+token probe."""
    gen = bcfg.gen
    out = []
    from src.data.generator import scenario_queries

    def pos_tok(scs, point):
        pos, tok, labs = [], [], {}
        for sc in scs:
            pre = sc["prefix_orig"]
            if point == "value_pos":
                for s, p in enumerate(sc["value_pos"]):
                    pos.append(p); tok.append(pre[p])
                    labs.setdefault("key", []).append(sc["keys"][s]); labs.setdefault("value", []).append(sc["values_orig"][s])
            elif point == "query_tok":
                pos.append(len(pre) - 1); tok.append(pre[-1])
                labs.setdefault("slot0_value", []).append(sc["values_orig"][0]); labs.setdefault("last_value", []).append(sc["values_orig"][-1])
            else:
                for r in scenario_queries(sc, gen, "orig"):
                    pos.append(r["qpos"]); tok.append(r["tokens"][-1])
                    labs.setdefault("answer", []).append(gen.vocab().value_index(r["target"])); labs.setdefault("qkey", []).append(r["key"])
        return np.array(pos), np.array(tok), {k: np.array(v) for k, v in labs.items()}

    for point, lab, ncls in PROBES:
        nc = getattr(gen, ncls)
        ptr, ttr, ltr = pos_tok(sets["train"], point)
        pte, tte, lte = pos_tok(sets["test"], point)
        maj = np.bincount(ltr[lab], minlength=nc).argmax()
        out.append(dict(point=point, target=lab, baseline="majority", acc=float((lte[lab] == maj).mean())))
        out.append(dict(point=point, target=lab, baseline="position_token",
                        acc=positional_baseline((ptr, ttr), (pte, tte), None, None, ltr[lab], lte[lab], nc, device)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.overrides))
    device = get_device(cfg.get("analysis", {}).get("device", "auto"))
    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    acfg = cfg.get("analysis", {})
    run_dir = resolve(cfg["run_dir"])
    out = run_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    sets = eval_sets(bcfg, acfg)
    baselines(sets, bcfg, device).to_csv(out / "probe_baselines.csv", index=False)
    per = out / "per_run"
    per.mkdir(exist_ok=True)
    for arch in cfg["archs"]:
        for seed in cfg["seeds"]:
            rd = run_dir / arch / f"seed{seed}"
            if not (rd / "best.pt").exists():
                print(f"[analyze] skip {rd} (no checkpoint)")
                continue
            if (per / f"probes_{arch}_seed{seed}.csv").exists() and not acfg.get("overwrite", False):
                print(f"[analyze] {arch} seed{seed}: results exist, skipping")
                continue
            p, d = analyze_run(rd, arch, seed, sets, bcfg, acfg, device)
            p.to_csv(per / f"probes_{arch}_seed{seed}.csv", index=False)
            d.to_csv(per / f"stats_{arch}_seed{seed}.csv", index=False)
    # combined tables over every analysed run
    pd.concat([pd.read_csv(f) for f in sorted(per.glob("probes_*.csv"))]).to_csv(out / "probes.csv", index=False)
    pd.concat([pd.read_csv(f) for f in sorted(per.glob("stats_*.csv"))]).to_csv(out / "activation_stats.csv", index=False)
    write_json(out / "analysis_meta.json", dict(config=cfg, n_sets={k: len(v) for k, v in sets.items()}))
    print(f"[analyze] wrote {out}")


if __name__ == "__main__":
    main()
