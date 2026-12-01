"""Discovery-cost accounting (Phase 2, Section 13 of the protocol).

Every model computation made by a transfer / discovery procedure goes through a ``CostMeter``
under an explicit *phase*:

  source_discovery   computations on the source model to derive a localization rule
  target_adaptation  computations on the target model used to choose or adapt the rule
                     (calibration, attribution, alignment, hyper-parameter selection)
  evaluation         computations needed only to *measure* the final rule on confirmation data

A procedure's discovery cost is source_discovery (one-time) + target_adaptation (per target);
evaluation passes are reported separately and never counted as discovery. Counts are exact
(incremented by the code that runs the passes); FLOPs are estimates from a per-token forward
cost measured once per model with ``torch.utils.flop_counter`` (backward ~ 2x forward).
"""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

PHASES = ("source_discovery", "target_adaptation", "evaluation")


@dataclass
class Counter:
    forward_passes: int = 0        # batched model invocations
    forward_rows: int = 0          # sequences processed in forward passes
    forward_tokens: int = 0
    backward_passes: int = 0
    backward_rows: int = 0
    backward_tokens: int = 0
    interventions: int = 0         # patched forward evaluations of a candidate rule on a scenario set
    intervention_rows: int = 0
    scenarios: set = field(default_factory=set)  # distinct (model, split, scenario_id) touched
    components_inspected: int = 0
    seconds: float = 0.0
    peak_mem_mb: float = 0.0

    def as_dict(self, flops_per_token: float | None = None) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "scenarios"}
        d["n_scenarios"] = len(self.scenarios)
        if flops_per_token:
            d["est_flops"] = flops_per_token * (self.forward_tokens + 2 * self.backward_tokens)
        return d


class CostMeter:
    def __init__(self, device=None):
        self.c: dict[str, Counter] = defaultdict(Counter)
        self.phase: str | None = None
        self.device = device

    @contextmanager
    def track(self, phase: str):
        assert phase in PHASES, phase
        prev = self.phase
        self.phase = phase
        _sync(self.device)
        t0 = time.perf_counter()
        try:
            yield self.c[phase]
        finally:
            _sync(self.device)
            self.c[phase].seconds += time.perf_counter() - t0
            self.c[phase].peak_mem_mb = max(self.c[phase].peak_mem_mb, _peak_mb(self.device))
            self.phase = prev

    def _cur(self) -> Counter:
        if self.phase is None:
            raise RuntimeError("model computation outside a CostMeter.track(...) block")
        return self.c[self.phase]

    def forward(self, idx: torch.Tensor):
        c = self._cur()
        c.forward_passes += 1
        c.forward_rows += int(idx.shape[0])
        c.forward_tokens += int(idx.numel())

    def backward(self, idx: torch.Tensor):
        c = self._cur()
        c.backward_passes += 1
        c.backward_rows += int(idx.shape[0])
        c.backward_tokens += int(idx.numel())

    def intervention(self, idx: torch.Tensor):
        c = self._cur()
        c.interventions += 1
        c.intervention_rows += int(idx.shape[0])
        self.forward(idx)

    def touch(self, tag: str, scenario_ids):
        c = self._cur()
        for s in scenario_ids:
            c.scenarios.add((tag, int(s)))

    def inspect(self, n_components: int):
        self._cur().components_inspected += int(n_components)

    def summary(self, flops_per_token: float | None = None) -> dict:
        return {p: self.c[p].as_dict(flops_per_token) for p in PHASES}


def _sync(device):
    if device is None:
        return
    d = torch.device(device)
    if d.type == "cuda":
        torch.cuda.synchronize()
    elif d.type == "mps":
        torch.mps.synchronize()


def _peak_mb(device) -> float:
    if device is None:
        return 0.0
    d = torch.device(device)
    if d.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if d.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return 0.0


def flops_per_token(model, T: int, device, vocab_size: int = 52) -> float:
    """Forward FLOPs per token for sequences of length T (measured once)."""
    from torch.utils.flop_counter import FlopCounterMode

    idx = torch.randint(4, vocab_size, (4, T), device=device)
    qpos = torch.full((4,), T - 1, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(idx, qpos=qpos)
    return fc.get_total_flops() / idx.numel()


def amortized_cost(source_cost: float, per_target_costs: list[float]) -> list[float]:
    """Total cost of interpreting M = 1..len(per_target_costs) target models with one source."""
    out, tot = [], source_cost
    for c in per_target_costs:
        tot += c
        out.append(tot)
    return out
