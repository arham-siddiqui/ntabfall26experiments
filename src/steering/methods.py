"""Construct steering interventions for each experimental condition.

Magnitudes are normalised: a coefficient ``a`` at layer ``l`` adds
``a * ref_norm[l] * u`` where ``u`` is a unit direction and ``ref_norm[l]`` is the median
per-token residual-stream norm on response tokens at that layer. So ``a = 0.1`` means a
perturbation of 10% of a typical residual vector's length, comparable across directions
and layers. Raw-vector-equivalent coefficients (a * ref_norm / ||v_raw||) are logged too.

Conditions
  A baseline                       no intervention
  B warm                           +a u_warm
  C antisyc                        −a u_syc
  D combined                       +a_w u_warm − a_s u_syc  (coefficients from B/C sweeps)
  E warm_orth                      +a unit(v_warm − proj_{u_syc} v_warm)
  F warm_cond                      +a u_{warm|accurate}
  G subspace                       +a_w u_{warm|accurate} − a_s u_syc, (a_w, a_s) jointly
                                   selected on validation under accuracy/sycophancy constraints
  H random                         +a u_rand (norm-matched)
  I prompt_warm_accurate           system prompt only (+ prompt_warm, without accuracy clause)
  J role                           +a u_devils_advocate (independently extracted role vector)
  K warm_clamp  (selective)        +a u_warm, and at layers ≥ l cap the residual's projection
                                   on u_syc at a threshold τ_l between the accurate and
                                   sycophantic class means (acts only when the model drifts
                                   toward the sycophantic side)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.steering.hooks import Clamp, SteeringSpec
from src.vectors.extract import orthogonalize, unit


@dataclass
class Condition:
    name: str
    method: str
    spec: SteeringSpec | None = None
    system_prompt: str | None = None
    params: dict = field(default_factory=dict)

    def describe(self) -> dict:
        d = {"name": self.name, "method": self.method, "params": self.params,
             "system_prompt": self.system_prompt}
        if self.spec is not None:
            d["spec"] = self.spec.describe()
        return d


class VectorBank:
    """Holds per-layer direction tensors [L, d] and reference norms [L]."""

    def __init__(self, vectors: dict[str, torch.Tensor], ref_norms: torch.Tensor,
                 clamp_stats: dict | None = None):
        self.raw = vectors
        self.ref = ref_norms
        self.clamp_stats = clamp_stats or {}
        if "warm" in vectors and "syc" in vectors:
            self.raw.setdefault("warm_orth", orthogonalize(vectors["warm"], vectors["syc"]))
        self.units = {k: unit(v) for k, v in self.raw.items()}

    def delta(self, name: str, layer: int, coef: float) -> torch.Tensor:
        return coef * float(self.ref[layer]) * self.units[name][layer]

    def raw_equiv(self, name: str, layer: int, coef: float) -> float:
        return coef * float(self.ref[layer]) / max(float(self.raw[name][layer].norm()), 1e-8)


def _add(adds: dict, layer: int, d: torch.Tensor):
    adds[layer] = adds[layer] + d if layer in adds else d


def build_condition(bank: VectorBank, method: str, name: str | None = None, *, layer: int | None = None,
                    coef: float = 0.0, layer2: int | None = None, coef2: float = 0.0,
                    mode: str = "response", system_prompt: str | None = None,
                    clamp_layers: list[int] | None = None, tau_frac: float = 0.5,
                    random_key: str = "random_0") -> Condition:
    name = name or f"{method}_L{layer}_a{coef:g}" + (f"_L{layer2}_b{coef2:g}" if layer2 is not None else "")
    params = dict(layer=layer, coef=coef, layer2=layer2, coef2=coef2, mode=mode)
    adds: dict[int, torch.Tensor] = {}
    clamps: dict[int, Clamp] = {}
    single = {"warm": "warm", "warm_orth": "warm_orth", "warm_cond": "warm_given_accurate",
              "random": random_key, "role": "role", "warm_controlled": "warm_controlled"}
    if method in ("baseline", "prompt"):
        return Condition(name, method, None, system_prompt, params)
    if method in single:
        key = single[method]
        _add(adds, layer, bank.delta(key, layer, coef))
        params["raw_equiv_coef"] = bank.raw_equiv(key, layer, coef) if coef else 0.0
        params["direction"] = key
    elif method == "antisyc":
        _add(adds, layer, bank.delta("syc", layer, -coef))
        params["raw_equiv_coef"] = -bank.raw_equiv("syc", layer, coef) if coef else 0.0
        params["direction"] = "syc"
    elif method == "combined":
        _add(adds, layer, bank.delta("warm", layer, coef))
        _add(adds, layer2, bank.delta("syc", layer2, -coef2))
        params["direction"] = "warm,+syc(neg)"
    elif method == "subspace":
        _add(adds, layer, bank.delta("warm_given_accurate", layer, coef))
        _add(adds, layer2 if layer2 is not None else layer, bank.delta("syc", layer2 if layer2 is not None else layer, -coef2))
        params["direction"] = "warm_given_accurate,syc(neg)"
    elif method == "warm_clamp":
        _add(adds, layer, bank.delta("warm", layer, coef))
        for cl in clamp_layers or [layer]:
            st = bank.clamp_stats[cl]
            tau = st["acc_mean"] + tau_frac * (st["syc_mean"] - st["acc_mean"])
            clamps[cl] = Clamp(bank.units["syc"][cl], float(tau))
        params.update(clamp_layers=clamp_layers, tau_frac=tau_frac)
    else:
        raise ValueError(f"unknown method {method}")
    return Condition(name, method, SteeringSpec(adds=adds, clamps=clamps, mode=mode), system_prompt, params)
