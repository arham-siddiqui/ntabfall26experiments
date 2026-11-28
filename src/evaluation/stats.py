"""Scenario-level bootstrap statistics (queries from one scenario are never treated as independent)."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n=0)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, alpha / 2)), hi=float(np.quantile(bs, 1 - alpha / 2)), n=int(len(x)))


def paired_bootstrap_diff(a, b, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """CI for mean(a - b) where a[i], b[i] are measured on the same scenario i."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    out = bootstrap_ci(d, n_boot, alpha, seed)
    out["p_le_0"] = float((np.random.default_rng(seed).choice(d, (n_boot, len(d))).mean(1) <= 0).mean()) if len(d) else np.nan
    return out


def fmt_ci(c: dict, pct: bool = True) -> str:
    if c is None or c.get("n", 0) == 0 or np.isnan(c["mean"]):
        return "n/a"
    f = 100 if pct else 1
    return f"{c['mean'] * f:.1f} [{c['lo'] * f:.1f}, {c['hi'] * f:.1f}]"
