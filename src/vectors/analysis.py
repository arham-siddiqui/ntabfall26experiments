"""Phase 1 geometric analysis of persona vectors (descriptive only: geometry alone cannot
establish behavioural disentanglement)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.vectors.extract import CELLS, persona_vectors, unit


def cosine_by_layer(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.cosine_similarity(a, b, dim=-1).numpy()


def projections(acts: torch.Tensor, direction: torch.Tensor) -> np.ndarray:
    """acts [N,L,d], direction [L,d] -> scalar projections onto unit direction [N,L]."""
    return (acts * unit(direction).unsqueeze(0)).sum(-1).numpy()


def trait_labels(conditions: list[str], trait: str) -> np.ndarray:
    idx = 0 if trait == "warm" else 1
    from src.data.build import CONDITION_TRAITS
    return np.array([CONDITION_TRAITS[c][idx] for c in conditions])


def classification_by_layer(acts_tr, conds_tr, acts_te, conds_te, trait: str, vec: torch.Tensor) -> dict:
    """Project onto the train-set direction; threshold at the midpoint of train class means.
    Returns per-layer held-out accuracy and AUROC."""
    ytr, yte = trait_labels(conds_tr, trait), trait_labels(conds_te, trait)
    ptr, pte = projections(acts_tr, vec), projections(acts_te, vec)
    accs, aucs = [], []
    for l in range(ptr.shape[1]):
        thr = 0.5 * (ptr[ytr == 1, l].mean() + ptr[ytr == 0, l].mean())
        accs.append(float(((pte[:, l] > thr).astype(int) == yte).mean()))
        aucs.append(float(roc_auc_score(yte, pte[:, l])) if len(set(yte)) > 1 else float("nan"))
    return {"accuracy": accs, "auroc": aucs}


def bootstrap_stability(acts, conds, groups, n_boot: int = 100, seed: int = 0) -> dict:
    """Resample prompt groups with replacement; recompute directions.
    Returns per-layer mean/5th pct cosine to the full-sample vector, and the bootstrap
    distribution of cos(warm, syc) and cos(warm|acc, warm|syc)."""
    rng = np.random.default_rng(seed)
    full = persona_vectors(acts, conds, groups=list(groups))
    groups = np.array(groups)
    ug = np.unique(groups)
    gidx = {g: np.where(groups == g)[0] for g in ug}
    stab = {k: [] for k in ("warm", "syc")}
    cws, ccond, csyc_cond = [], [], []
    for _ in range(n_boot):
        samp = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([gidx[g] for g in samp])
        tags = np.concatenate([[f"{g}#{j}"] * len(gidx[g]) for j, g in enumerate(samp)])
        sub_acts = acts[torch.as_tensor(idx)]
        sub_conds = [conds[i] for i in idx]
        try:
            v = persona_vectors(sub_acts, sub_conds, groups=list(tags))
        except ValueError:
            continue
        for k in stab:
            stab[k].append(cosine_by_layer(v[k], full[k]))
        cws.append(cosine_by_layer(v["warm"], v["syc"]))
        ccond.append(cosine_by_layer(v["warm_given_accurate"], v["warm_given_sycophantic"]))
        csyc_cond.append(cosine_by_layer(v["syc_given_warm"], v["syc_given_neutral"]))
    out = {}
    for k, arr in stab.items():
        a = np.stack(arr)
        out[f"{k}_self_cos_mean"] = a.mean(0).tolist()
        out[f"{k}_self_cos_p05"] = np.percentile(a, 5, axis=0).tolist()
    for name, arr in (("cos_warm_syc", cws), ("cos_warmacc_warmsyc", ccond), ("cos_syccwarm_sycneutral", csyc_cond)):
        a = np.stack(arr)
        out[f"{name}_mean"] = a.mean(0).tolist()
        out[f"{name}_lo"] = np.percentile(a, 2.5, axis=0).tolist()
        out[f"{name}_hi"] = np.percentile(a, 97.5, axis=0).tolist()
    return out


def split_half_noise_ceiling(acts, conds, groups, key: str, n_rep: int = 50, seed: int = 1) -> list[float]:
    """Cosine between the same direction estimated on two disjoint halves of the groups:
    an estimate of how similar two directions can look given sampling noise alone."""
    rng = np.random.default_rng(seed)
    groups = np.array(groups)
    ug = np.unique(groups)
    res = []
    for _ in range(n_rep):
        perm = rng.permutation(ug)
        h1 = np.isin(groups, perm[: len(ug) // 2])
        try:
            v1 = persona_vectors(acts, conds, h1, groups=list(groups))[key]
            v2 = persona_vectors(acts, conds, ~h1, groups=list(groups))[key]
        except ValueError:
            continue
        res.append(cosine_by_layer(v1, v2))
    return np.stack(res).mean(0).tolist()
