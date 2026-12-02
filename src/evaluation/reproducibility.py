"""Phase 2: cross-seed reproducibility of functional causal signatures (H1).

Signatures (``src/interpretability/signatures.py``) are indexed by functional role and layer, never
by raw neuron/head index, so models of the same architecture can be compared without alignment.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def _rank(x):
    x = np.asarray(x, float)
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    # average ranks for ties
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def cosine(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def cell_vector(sig: dict, keys: list[str]) -> np.ndarray:
    return np.array([sig["cells"].get(k, {}).get("norm_effect", np.nan) for k in keys])


def pairwise_similarity(sigs: dict, confirm_seeds: set) -> pd.DataFrame:
    """All within-architecture model pairs: Pearson / Spearman of cell effects, cosine of layer profiles."""
    rows = []
    archs = sorted({a for a, _ in sigs})
    for arch in archs:
        ms = sorted(s for a, s in sigs if a == arch)
        for s1, s2 in itertools.combinations(ms, 2):
            A, B = sigs[(arch, s1)], sigs[(arch, s2)]
            keys = sorted(set(A["cells"]) & set(B["cells"]))
            rows.append(dict(arch=arch, pair=f"{s1}–{s2}", **{"involves confirm": bool({s1, s2} & set(confirm_seeds))},
                             **{"cells spearman": spearman(cell_vector(A, keys), cell_vector(B, keys)),
                                "cells pearson": pearson(cell_vector(A, keys), cell_vector(B, keys)),
                                "write cos": cosine(A["write_resid"], B["write_resid"]),
                                "state cos": cosine(A["state"], B["state"]),
                                "read cos": cosine(A["read"], B["read"]),
                                "read-ablation cos": cosine(A["read_ablation"], B["read_ablation"]),
                                "roles spearman": spearman([A["roles"][r]["norm_effect"] for r in sorted(A["roles"]) if r in B["roles"]],
                                                           [B["roles"][r]["norm_effect"] for r in sorted(A["roles"]) if r in B["roles"]])}))
    return pd.DataFrame(rows)


def rule_jaccard(a, b) -> float:
    a, b = set(map(tuple, a)), set(map(tuple, b))
    return len(a & b) / max(1, len(a | b))
