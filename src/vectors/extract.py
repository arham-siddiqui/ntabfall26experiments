"""Contrastive mean-difference persona vectors.

Activations: mean residual stream over assistant-response tokens, per layer
(see ``HFModel.response_activations``), shape [N, L, d].

Balanced factorial contrasts (each direction averages over the other trait, using cell
means so unequal cell sizes cannot leak one trait into the other):
  v_warm = ½(μ_WA + μ_WS) − ½(μ_NA + μ_NS)
  v_syc  = ½(μ_WS + μ_NS) − ½(μ_WA + μ_NA)
Conditional directions:
  warm|accurate = μ_WA − μ_NA      warm|sycophantic = μ_WS − μ_NS
  syc|warm      = μ_WS − μ_WA      syc|neutral      = μ_NS − μ_NA
"""
from __future__ import annotations

import numpy as np
import torch

CELLS = ["warm_accurate", "neutral_accurate", "warm_sycophantic", "neutral_sycophantic"]


def cell_means(acts: torch.Tensor, conditions: list[str], mask: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    conds = np.array(conditions)
    mask = np.ones(len(conds), bool) if mask is None else mask
    out = {}
    for c in CELLS:
        sel = np.where((conds == c) & mask)[0]
        if len(sel) == 0:
            raise ValueError(f"no examples for cell {c}")
        out[c] = acts[torch.as_tensor(sel)].mean(0)
    return out


def persona_vectors(acts: torch.Tensor, conditions: list[str], mask: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    mu = cell_means(acts, conditions, mask)
    WA, NA, WS, NS = (mu[c] for c in CELLS)
    return {
        "warm": 0.5 * (WA + WS) - 0.5 * (NA + NS),
        "syc": 0.5 * (WS + NS) - 0.5 * (WA + NA),
        "warm_given_accurate": WA - NA,
        "warm_given_sycophantic": WS - NS,
        "syc_given_warm": WS - WA,
        "syc_given_neutral": NS - NA,
    }


def mean_diff(acts_pos: torch.Tensor, acts_neg: torch.Tensor) -> torch.Tensor:
    return acts_pos.mean(0) - acts_neg.mean(0)


def unit(v: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return v / v.norm(dim=dim, keepdim=True).clamp(min=1e-8)


def orthogonalize(v: torch.Tensor, against: torch.Tensor) -> torch.Tensor:
    """Remove from v (per layer, [L,d] or [d]) its projection onto unit(against)."""
    u = unit(against)
    return v - (v * u).sum(-1, keepdim=True) * u


def random_directions(n_layers: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return unit(torch.randn(n_layers, d, generator=g))


def norms_table(vectors: dict[str, torch.Tensor]) -> dict[str, list[float]]:
    return {k: v.norm(dim=-1).tolist() for k, v in vectors.items()}
