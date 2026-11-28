"""Shared instrumentation interface for all architectures.

Models call ``self.site(name, tensor)`` at every instrumented point. Outside a ``capture`` or
``patch`` context this is the identity, so instrumentation cannot change outputs (tested).

    with model.capture(["L0.attn_out", "L1.state"]) as cache:
        logits = model(idx, qpos=qpos)
    cache["L1.state"]  # tensor

    with model.patch({"L1.state": lambda s: s_cf}):
        logits = model(idx, qpos=qpos)

Memory-state sites (``L{l}.state``) are only computed when they are captured or patched,
because they require ``qpos`` (the query position whose memory is read out). They hold the
architecture's exact recurrent memory as seen by the query position (see each model).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable

import torch
from torch import nn


class HookedModel(nn.Module):
    site_names: list[str]

    def __init__(self):
        super().__init__()
        self._cache: dict | None = None
        self._capture: set[str] = set()
        self._patches: dict[str, Callable] = {}
        self._detach = True

    def site(self, name: str, x: torch.Tensor) -> torch.Tensor:
        fn = self._patches.get(name)
        if fn is not None:
            x = fn(x)
        if self._cache is not None and (name in self._capture or "*" in self._capture):
            self._cache[name] = x.detach() if self._detach else x
        return x

    def wants(self, name: str) -> bool:
        return name in self._patches or (
            self._cache is not None and (name in self._capture or "*" in self._capture)
        )

    @contextmanager
    def capture(self, names, detach: bool = True):
        prev = (self._cache, self._capture, self._detach)
        cache: dict = {}
        self._cache, self._capture, self._detach = cache, set(names), detach
        try:
            yield cache
        finally:
            self._cache, self._capture, self._detach = prev

    @contextmanager
    def patch(self, patches: dict[str, Callable]):
        prev = self._patches
        self._patches = {**prev, **patches}
        try:
            yield
        finally:
            self._patches = prev

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def answer_logits(self, idx, qpos) -> torch.Tensor:
        logits = self(idx, qpos=qpos)
        return logits[torch.arange(idx.shape[0], device=idx.device), qpos]


def rope_rotate(phases: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pairwise rotation exactly as in upstream BDH ``Attention.rope`` (pairs (2i, 2i+1))."""
    v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
    phases = (phases % 1) * (2 * torch.pi)
    return (v * torch.cos(phases)).to(v.dtype) + (v_rot * torch.sin(phases)).to(v.dtype)


def rope_phasor(phases: torch.Tensor) -> torch.Tensor:
    """Complex unit phasors for one member of each rotation pair (pairs share a frequency)."""
    ph = (phases[..., ::2] % 1) * (2 * torch.pi)
    return torch.polar(torch.ones_like(ph), ph)


def rope_apply(phasor: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Same result as ``rope_rotate`` (out[2i] = a cos - b sin, out[2i+1] = b cos + a sin) but
    computed as a complex multiplication, which is ~4x faster on MPS."""
    shp = v.shape
    vc = torch.view_as_complex(v.float().contiguous().view(*shp[:-1], shp[-1] // 2, 2))
    return torch.view_as_real(vc * phasor).view(shp).to(v.dtype)


def rope_freqs(n: int, theta: float) -> torch.Tensor:
    """Upstream BDH ``get_freqs`` (quantized so both members of a pair share a frequency)."""
    q = (torch.arange(0, n, 1, dtype=torch.float32) / 2).floor() * 2
    return 1.0 / (theta ** (q / n)) / (2 * torch.pi)


def prefix_mask(T: int, qpos: torch.Tensor) -> torch.Tensor:
    """(B, T) float mask with 1 for positions strictly before qpos."""
    ar = torch.arange(T, device=qpos.device)
    return (ar[None, :] < qpos[:, None]).float()
