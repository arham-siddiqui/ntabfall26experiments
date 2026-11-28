"""Instrumented adaptation of the official BDH-GPU implementation.

Upstream: https://github.com/pathwaycom/bdh (see third_party/bdh_upstream/UPSTREAM.md for the commit).
The computation is unchanged: shared encoder / encoder_v / decoder across layers, sparse
ReLU neuron activations, Q = K = rotated sparse activations, values = residual stream,
strictly-causal (diagonal excluded) un-normalised linear attention, and the same LayerNorm
placement. Parameter names match upstream so state dicts are interchangeable (tested).

Additions (all identity unless captured/patched):
  * ``self.site(...)`` instrumentation points.
  * ``qpos`` argument enabling the exact recurrent synaptic state at the query position.

Synaptic state. Upstream computes, per layer and head h,
    yKV_t = sum_{s<t} (QR_t . KR_s) x_s       with  QR_t = RoPE_t(x_sparse_t), KR = QR
          = QR_t @ S_t,       S_t = sum_{s<t} KR_s^T x_s   in R^{N x D}
so S_t (``L{l}.state``, shape (B, nh, N, D)) is an exact recurrent form of the attention:
row n of S_t is the synaptic memory associated with (rotated) neuron n of head h. RoPE is
included via KR (absolute-position rotations whose products give the relative phase), and
the attention has no scaling/normaliser upstream; the post-attention LayerNorm is applied
after the read-out exactly as upstream. Equivalence with the parallel form is tested.
Note: RoPE mixes neuron pairs (2i, 2i+1), so state rows are in the rotated basis.
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F
from torch import nn

from .hooks import HookedModel, prefix_mask, rope_apply, rope_freqs, rope_phasor


@dataclasses.dataclass
class BDHConfig:
    n_layer: int = 6
    n_embd: int = 128
    dropout: float = 0.0
    n_head: int = 4
    mlp_internal_dim_multiplier: int = 64
    vocab_size: int = 64
    rope_theta: float = 2**16


class Attention(nn.Module):
    def __init__(self, config: BDHConfig):
        super().__init__()
        nh, D = config.n_head, config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.freqs = nn.Buffer(rope_freqs(N, config.rope_theta).view(1, 1, 1, N))


class BDH(HookedModel):
    arch = "bdh"

    def __init__(self, config: BDHConfig):
        super().__init__()
        self.config = config
        nh, D = config.n_head, config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.N = N
        self.decoder = nn.Parameter(torch.zeros((nh * N, D)).normal_(std=0.02))
        self.encoder = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.attn = Attention(config)
        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.embed = nn.Embedding(config.vocab_size, D)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.drop = nn.Dropout(config.dropout)
        self.encoder_v = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.lm_head = nn.Parameter(torch.zeros((D, config.vocab_size)).normal_(std=0.02))
        self.n_layer = config.n_layer

    def forward(self, idx, qpos=None):
        C = self.config
        B, T = idx.size()
        D, nh, N = C.n_embd, C.n_head, self.N

        x = self.embed(idx).unsqueeze(1)
        x = self.ln(x)  # B, 1, T, D
        x = self.site("embed", x)

        phases = torch.arange(T, device=idx.device, dtype=torch.float32).view(1, 1, -1, 1) * self.attn.freqs
        phasor = rope_phasor(phases)
        bidx = torch.arange(B, device=idx.device)
        # (B,1,T,D) @ (nh,D,N) computed as one flat matmul (identical result, much faster on MPS)
        enc = self.encoder.permute(1, 0, 2).reshape(D, nh * N)

        for l in range(C.n_layer):
            x = self.site(f"L{l}.resid_pre", x)
            x_sparse = F.relu(x.reshape(B * T, D) @ enc).view(B, T, nh, N).transpose(1, 2)  # B, nh, T, N
            x_sparse = self.site(f"L{l}.x_sparse", x_sparse)

            QR = rope_apply(phasor, x_sparse)
            KR = self.site(f"L{l}.attn_k", QR)  # identity unless patched: K is Q upstream
            Vv = self.site(f"L{l}.attn_v", x)  # B, 1, T, D
            yKV = (QR @ KR.mT).tril(diagonal=-1) @ Vv  # B, nh, T, D

            sname = f"L{l}.state"
            if qpos is not None and self.wants(sname):
                m = prefix_mask(T, qpos)  # strictly before the query
                S = torch.einsum("bhtn,btd->bhnd", KR * m[:, None, :, None], Vv[:, 0])
                S = self.site(sname, S)
                yq = torch.einsum("bhn,bhnd->bhd", QR[bidx, :, qpos], S)
                yKV = yKV.index_put((bidx[:, None].expand(B, nh), torch.arange(nh, device=idx.device)[None, :].expand(B, nh), qpos[:, None].expand(B, nh)), yq)

            yKV = self.site(f"L{l}.attn_out", yKV)
            yKV = self.ln(yKV)
            y_sparse = F.relu(torch.bmm(yKV.transpose(0, 1).reshape(nh, B * T, D), self.encoder_v)).view(nh, B, T, N).transpose(0, 1)
            y_sparse = self.site(f"L{l}.y_sparse", y_sparse)
            xy_sparse = x_sparse * y_sparse  # B, nh, T, N
            xy_sparse = self.site(f"L{l}.xy_sparse", xy_sparse)
            xy_sparse = self.drop(xy_sparse)
            yMLP = xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder
            yMLP = self.site(f"L{l}.mlp_out", yMLP)
            y = self.ln(yMLP)
            x = self.ln(x + y)
            x = self.site(f"L{l}.resid_post", x)

        return x.view(B, T, D) @ self.lm_head

    # --- metadata used by analysis code -----------------------------------------
    def neuron_sites(self):
        return [f"L{l}.{s}" for l in range(self.n_layer) for s in ("x_sparse", "y_sparse", "xy_sparse")]

    def resid_sites(self):
        return [f"L{l}.resid_post" for l in range(self.n_layer)]
