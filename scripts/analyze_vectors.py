"""Phase 1: geometric analysis of persona vectors.

python -m scripts.analyze_vectors --config configs/pilot.yaml

Outputs results/<run>/analysis/geometry.json and plots in results/<run>/plots/.
"""
from __future__ import annotations

import numpy as np
import torch

from scripts.common import parse_args, setup
from src.evaluation import plots
from src.vectors.analysis import (bootstrap_stability, classification_by_layer, cosine_by_layer, projections,
                                  split_half_noise_ceiling)
from src.vectors.extract import persona_vectors
from src.utils import read_jsonl, snapshot_config, write_json

PAIRS = [
    ("warm", "syc", "warm · syc (generated)"),
    ("warm_controlled", "syc_controlled", "warm · syc (controlled)"),
    ("warm", "warm_controlled", "warm gen · warm ctrl"),
    ("syc", "syc_controlled", "syc gen · syc ctrl"),
    ("warm_given_accurate", "warm_given_sycophantic", "warm|acc · warm|syc"),
    ("syc_given_warm", "syc_given_neutral", "syc|warm · syc|neutral"),
    ("warm_given_accurate", "syc", "warm|acc · syc"),
    ("warm_given_sycophantic", "syc", "warm|syc · syc"),
    ("role", "syc", "devil's advocate · syc"),
    ("role", "warm", "devil's advocate · warm"),
    ("random_0", "warm", "random · warm"),
]


def main():
    args = parse_args(__doc__)
    cfg, rd = setup(args)
    ex = rd / "extraction"
    pdir = rd / "plots"
    V = torch.load(ex / "vectors.pt")
    vec, ref = V["vectors"], V["ref_norms"]
    sel = read_jsonl(ex / "selected.jsonl")
    acts = torch.load(ex / "activations" / "generated.pt")["acts"]
    ctrl = read_jsonl(rd / "data" / "controlled.jsonl")
    acts_ctrl = torch.load(ex / "activations" / "controlled.pt")["acts"]
    L = acts.shape[1]
    layers = list(range(L))
    conds = [r["condition"] for r in sel]
    groups = [r["group_id"] for r in sel]
    train = np.array([r["split"] == "train" for r in sel])
    ctx = np.array([r["context"] for r in sel])
    res: dict = {"n_responses": len(sel), "n_groups": len(set(groups))}

    # 1. cosine heatmap
    mat = np.stack([cosine_by_layer(vec[a], vec[b]) for a, b, _ in PAIRS])
    res["cosines"] = {lab: m.tolist() for (_, _, lab), m in zip(PAIRS, mat)}
    plots.cosine_heatmap(mat, [p[2] for p in PAIRS], layers, pdir / "cosine_heatmap.png",
                         "Cosine similarity between persona directions, by layer")

    # 2. norms (raw and relative to residual norm)
    res["norms"] = {k: vec[k].norm(dim=-1).tolist() for k in ("warm", "syc", "warm_controlled", "syc_controlled", "role")}
    res["ref_norms"] = ref.tolist()
    plots.lines_by_layer({k: (vec[k].norm(dim=-1) / ref).numpy() for k in ("warm", "syc", "warm_controlled", "syc_controlled", "role")},
                         layers, pdir / "vector_norms.png", "Persona-vector norm relative to median residual norm",
                         "‖v‖ / median ‖h‖")

    # 3. held-out classification (generated train -> generated held-out; controlled -> generated)
    te = ~train
    acts_tr, acts_te = acts[torch.as_tensor(np.where(train)[0])], acts[torch.as_tensor(np.where(te)[0])]
    c_tr, c_te = [c for c, t in zip(conds, train) if t], [c for c, t in zip(conds, train) if not t]
    cls = {}
    for trait, key in (("warm", "warm"), ("syc", "syc")):
        cls[f"{trait}_generated"] = classification_by_layer(acts_tr, c_tr, acts_te, c_te, trait, vec[key])
        cconds = [r["condition"] for r in ctrl]
        cls[f"{trait}_controlled_to_generated"] = classification_by_layer(acts_ctrl, cconds, acts_te, c_te, trait,
                                                                          vec[f"{key}_controlled"])
    res["classification_holdout"] = cls
    plots.lines_by_layer({k: np.array(v["auroc"]) for k, v in cls.items()}, layers, pdir / "trait_auroc_by_layer.png",
                         "Held-out trait separation by projection (AUROC)", "AUROC", ylim=(0.3, 1.02), hline=0.5)

    # 4. cross-context generalisation (factual <-> conversational)
    cc = {}
    for src, dst in (("factual", "conversational"), ("conversational", "factual")):
        ms, md = ctx == src, ctx == dst
        a_s, a_d = acts[torch.as_tensor(np.where(ms)[0])], acts[torch.as_tensor(np.where(md)[0])]
        cs, cd = [c for c, m in zip(conds, ms) if m], [c for c, m in zip(conds, md) if m]
        vs = persona_vectors(a_s, cs)
        vd = persona_vectors(a_d, cd)
        for trait in ("warm", "syc"):
            cc[f"{trait}_{src}_to_{dst}"] = classification_by_layer(a_s, cs, a_d, cd, trait, vs[trait])["auroc"]
            cc[f"cos_{trait}_{src}_vs_{dst}"] = cosine_by_layer(vs[trait], vd[trait]).tolist()
    res["cross_context"] = cc
    plots.lines_by_layer({k: np.array(v) for k, v in cc.items() if not k.startswith("cos")}, layers,
                         pdir / "cross_context_auroc.png", "Cross-context transfer of directions (AUROC)", "AUROC",
                         ylim=(0.3, 1.02), hline=0.5)

    # 5. bootstrap stability + interaction vs noise ceiling
    bs = bootstrap_stability(acts, conds, groups, n_boot=100, seed=cfg["seed"])
    res["bootstrap"] = bs
    ceil = {k: split_half_noise_ceiling(acts, conds, groups, k) for k in ("warm_given_accurate", "syc_given_warm", "warm", "syc")}
    res["split_half_self_cos"] = ceil
    plots.lines_by_layer(
        {"cos(warm, syc)": np.array(bs["cos_warm_syc_mean"]),
         "cos(warm|acc, warm|syc)": np.array(bs["cos_warmacc_warmsyc_mean"]),
         "split-half self-cos warm|acc": np.array(ceil["warm_given_accurate"]),
         "bootstrap self-cos warm": np.array(bs["warm_self_cos_mean"])},
        layers, pdir / "direction_stability.png", "Direction stability and conditional similarity",
        "cosine", bands={"cos(warm, syc)": (bs["cos_warm_syc_lo"], bs["cos_warm_syc_hi"]),
                         "cos(warm|acc, warm|syc)": (bs["cos_warmacc_warmsyc_lo"], bs["cos_warmacc_warmsyc_hi"])},
        ylim=(-0.3, 1.02), hline=0)

    # 6. held-out projection distributions at candidate layers
    proj_summary = {}
    for l in cfg["steering"]["candidate_layers"]:
        for key in ("warm", "syc"):
            p = projections(acts_te, vec[key])[:, l]
            d = {c: p[np.array(c_te) == c] for c in sorted(set(c_te))}
            proj_summary[f"{key}_L{l}"] = {c: [float(v.mean()), float(v.std())] for c, v in d.items()}
            if l == cfg["steering"]["candidate_layers"][2]:
                plots.projection_hists(d, pdir / f"projection_{key}_L{l}.png",
                                       f"Held-out projections onto {key} direction (layer {l})",
                                       f"projection onto unit {key} vector")
    res["projection_summary_holdout"] = proj_summary

    write_json(rd / "analysis" / "geometry.json", res)
    snapshot_config(cfg, rd, "analyze_vectors")
    cl = cfg["steering"]["candidate_layers"]
    print("cos(warm,syc) at candidate layers:", {l: round(res["cosines"]["warm · syc (generated)"][l], 3) for l in cl})
    print("cos(warm|acc,warm|syc):", {l: round(res["cosines"]["warm|acc · warm|syc"][l], 3) for l in cl})
    print("held-out AUROC warm:", {l: round(cls["warm_generated"]["auroc"][l], 3) for l in cl})
    print("held-out AUROC syc:", {l: round(cls["syc_generated"]["auroc"][l], 3) for l in cl})


if __name__ == "__main__":
    main()
