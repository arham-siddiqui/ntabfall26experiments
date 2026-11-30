"""Residual-stream steering hooks.

``h_modified = h_original + delta_l`` at the output of decoder block ``l``, where
``delta_l = sum_k alpha_k * ref_norm_l * u_k`` is pre-computed by the caller (see
``src.steering.methods``). An optional *projection clamp* caps the component of the
residual along a unit direction ``u`` at a threshold ``tau``:
``h <- h - relu(h·u - tau) u`` (used by the selective intervention).

Position modes (which positions are modified):
  * ``all``         every position, prompt included
  * ``response``    final prompt position (prefill) + every generated position  [default]
  * ``generated``   generated positions only (decode steps)
  * ``prompt_last`` final prompt position only

During HF generation with a KV cache, the prefill call has seq_len > 1 and every
decode step has seq_len == 1, which is how prefill and decode are told apart.
Batches are left-padded, so index -1 is the final prompt token in every row.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch

MODES = ("all", "response", "generated", "prompt_last")


@dataclass
class Clamp:
    direction: torch.Tensor  # unit vector [d]
    threshold: float


@dataclass
class SteeringSpec:
    adds: dict[int, torch.Tensor] = field(default_factory=dict)   # layer -> delta [d]
    clamps: dict[int, Clamp] = field(default_factory=dict)        # layer -> clamp
    mode: str = "response"

    def is_noop(self) -> bool:
        return not self.clamps and all(float(v.abs().max()) == 0.0 for v in self.adds.values())

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "adds": {int(l): float(v.norm()) for l, v in self.adds.items()},
            "clamps": {int(l): float(c.threshold) for l, c in self.clamps.items()},
        }


def _position_mask(T: int, mode: str, device) -> torch.Tensor | None:
    """Return a [T] float mask, or None meaning 'modify nothing'."""
    prefill = T > 1
    if mode == "all":
        return torch.ones(T, device=device)
    if mode == "response":
        if prefill:
            m = torch.zeros(T, device=device)
            m[-1] = 1.0
            return m
        return torch.ones(T, device=device)
    if mode == "generated":
        return None if prefill else torch.ones(T, device=device)
    if mode == "prompt_last":
        if not prefill:
            return None
        m = torch.zeros(T, device=device)
        m[-1] = 1.0
        return m
    raise ValueError(f"unknown steering mode {mode!r}")


class _LayerHook:
    def __init__(self, delta: torch.Tensor | None, clamp: Clamp | None, mode: str):
        self.delta = delta
        self.clamp = clamp
        self.mode = mode
        self.calls = 0

    def __call__(self, _module, _inputs, output):
        self.calls += 1
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        mask = _position_mask(h.shape[1], self.mode, h.device)
        if mask is None:
            return output
        m = mask.to(h.dtype).view(1, -1, 1)
        if self.delta is not None:
            h = h + m * self.delta.to(device=h.device, dtype=h.dtype).view(1, 1, -1)
        if self.clamp is not None:
            u = self.clamp.direction.to(device=h.device, dtype=torch.float32)
            hf = h.float()
            excess = torch.relu(hf @ u - self.clamp.threshold)  # [B, T]
            hf = hf - (m.float() * excess.unsqueeze(-1)) * u.view(1, 1, -1)
            h = hf.to(h.dtype)
        if is_tuple:
            return (h,) + tuple(output[1:])
        return h


@contextlib.contextmanager
def steering(model_layers: torch.nn.ModuleList, spec: SteeringSpec | None, force: bool = False):
    """Install steering hooks for the duration of the context; always removed.
    A no-op spec installs nothing unless ``force`` (used to test zero-strength hooks)."""
    if spec is None or (spec.is_noop() and not force):
        yield []
        return
    if spec.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    handles, hooks = [], []
    try:
        for l in sorted(set(spec.adds) | set(spec.clamps)):
            hk = _LayerHook(spec.adds.get(l), spec.clamps.get(l), spec.mode)
            hooks.append(hk)
            handles.append(model_layers[l].register_forward_hook(hk))
        yield hooks
    finally:
        for h in handles:
            h.remove()


def hook_factory(model_layers, spec: SteeringSpec | None, force: bool = False):
    """Return a zero-arg callable producing a fresh steering context (for HFModel.generate)."""
    return lambda: steering(model_layers, spec, force=force)


def active_hook_count(model_layers: torch.nn.ModuleList) -> int:
    return sum(len(l._forward_hooks) for l in model_layers)
