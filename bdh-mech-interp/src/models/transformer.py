"""Decoder-only baselines: softmax Transformer and causal linear-attention Transformer.

Both are pre-LayerNorm, use RoPE on queries/keys (same pairwise rotation as BDH), and a
ReLU feed-forward block (ReLU so that activation-sparsity measurements are comparable with
BDH's ReLU neurons).

Linear attention (``attention="linear"``) uses the elu(x)+1 feature map with RoPE applied in
the numerator only (RoFormer, Su et al. 2021, Sec. 3.4.3):

    out_t = sum_{s<=t} (R_t phi(q_t) . R_s phi(k_s)) v_s / sum_{s<=t} phi(q_t) . phi(k_s)

Its exact recurrent state at the query position (prefix s < qpos) is exposed as
``L{l}.state`` = sum_s (R_s phi(k_s))^T v_s  (B, H, dh, dh) and ``L{l}.state_z`` =
sum_s phi(k_s)  (B, H, dh); the query token's own term is added on read-out.
For the softmax Transformer the memory is the KV cache (``L{l}.attn_k``/``L{l}.attn_v``
at prefix positions); there is no compact state.
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F
from torch import nn

from .hooks import HookedModel, prefix_mask, rope_freqs, rope_rotate


@dataclasses.dataclass
class TransformerConfig:
    n_layer: int = 4
    d_model: int = 256
    n_head: int = 4
    d_ff: int = 1024
    vocab_size: int = 64
    dropout: float = 0.0
    rope_theta: float = 10000.0
    attention: str = "softmax"  # or "linear"
    eps: float = 1e-6


class Block(nn.Module):
    def __init__(self, c: TransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.fc1 = nn.Linear(c.d_model, c.d_ff)
        self.fc2 = nn.Linear(c.d_ff, c.d_model)
        self.drop = nn.Dropout(c.dropout)


class Transformer(HookedModel):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = c = config
        assert c.d_model % c.n_head == 0
        self.arch = "transformer" if c.attention == "softmax" else "linear_attention"
        self.dh = c.d_model // c.n_head
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.register_buffer("freqs", rope_freqs(self.dh, c.rope_theta).view(1, 1, 1, self.dh), persistent=False)
        self.n_layer = c.n_layer
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _attn(self, l, q, k, v, phases, qpos):
        c = self.config
        B, H, T, dh = q.shape
        if c.attention == "softmax":
            qr, kr = rope_rotate(phases, q), rope_rotate(phases, k)
            return F.scaled_dot_product_attention(qr, kr, v, is_causal=True)
        # linear attention
        qf, kf = F.elu(q) + 1, F.elu(k) + 1
        qr, kr = rope_rotate(phases, qf), rope_rotate(phases, kf)
        causal = torch.ones(T, T, device=q.device, dtype=torch.bool).tril()
        num = (qr @ kr.mT).masked_fill(~causal, 0.0) @ v
        den = (qf @ kf.mT).masked_fill(~causal, 0.0).sum(-1, keepdim=True)
        out = num / (den + c.eps)
        sname, zname = f"L{l}.state", f"L{l}.state_z"
        if qpos is not None and (self.wants(sname) or self.wants(zname)):
            bidx = torch.arange(B, device=q.device)
            m = prefix_mask(T, qpos)[:, None, :, None]
            S = torch.einsum("bhtk,bhtv->bhkv", kr * m, v)
            z = (kf * m).sum(2)
            S = self.site(sname, S)
            z = self.site(zname, z)
            qr_q, qf_q = qr[bidx, :, qpos], qf[bidx, :, qpos]  # B,H,dh
            kr_q, kf_q, v_q = kr[bidx, :, qpos], kf[bidx, :, qpos], v[bidx, :, qpos]
            num_q = torch.einsum("bhk,bhkv->bhv", qr_q, S) + (qr_q * kr_q).sum(-1, keepdim=True) * v_q
            den_q = (qf_q * (z + kf_q)).sum(-1, keepdim=True)
            yq = num_q / (den_q + c.eps)
            hidx = torch.arange(H, device=q.device)[None, :].expand(B, H)
            out = out.index_put((bidx[:, None].expand(B, H), hidx, qpos[:, None].expand(B, H)), yq)
        return out

    def readout(self, q, k, v, qpos):
        """Attention output at ``qpos`` (B,H,dh) from full q,k,v (B,H,T,dh), attending to s <= qpos.

        Used for query-only memory patching: the query reads a (patched) KV cache while all
        prefix positions keep their original computation. Matches the parallel forward exactly
        when k, v are unpatched (tested)."""
        c = self.config
        B, H, T, dh = q.shape
        bidx = torch.arange(B, device=q.device)
        phases = torch.arange(T, device=q.device, dtype=torch.float32).view(1, 1, -1, 1) * self.freqs
        mask = (torch.arange(T, device=q.device)[None, :] <= qpos[:, None])[:, None, :]  # B,1,T
        if c.attention == "softmax":
            qr, kr = rope_rotate(phases, q), rope_rotate(phases, k)
            s = torch.einsum("bhd,bhtd->bht", qr[bidx, :, qpos], kr) / dh**0.5
            s = s.masked_fill(~mask, float("-inf")).softmax(-1)
            return torch.einsum("bht,bhtd->bhd", s, v)
        qf, kf = F.elu(q) + 1, F.elu(k) + 1
        qr, kr = rope_rotate(phases, qf), rope_rotate(phases, kf)
        num = torch.einsum("bhd,bhtd->bht", qr[bidx, :, qpos], kr).masked_fill(~mask, 0.0)
        den = torch.einsum("bhd,bhtd->bht", qf[bidx, :, qpos], kf).masked_fill(~mask, 0.0).sum(-1, keepdim=True)
        return torch.einsum("bht,bhtd->bhd", num, v) / (den + c.eps)

    def forward(self, idx, qpos=None):
        c = self.config
        B, T = idx.shape
        H, dh = c.n_head, self.dh
        phases = torch.arange(T, device=idx.device, dtype=torch.float32).view(1, 1, -1, 1) * self.freqs
        x = self.site("embed", self.embed(idx))
        for l, blk in enumerate(self.blocks):
            x = self.site(f"L{l}.resid_pre", x)
            q, k, v = blk.qkv(blk.ln1(x)).split(c.d_model, dim=-1)
            q, k, v = (t.view(B, T, H, dh).transpose(1, 2) for t in (q, k, v))
            q = self.site(f"L{l}.attn_q", q)
            k = self.site(f"L{l}.attn_k", k)
            v = self.site(f"L{l}.attn_v", v)
            o = self._attn(l, q, k, v, phases, qpos)
            o = self.site(f"L{l}.attn_heads", o)  # B,H,T,dh
            a = blk.drop(blk.proj(o.transpose(1, 2).reshape(B, T, c.d_model)))
            a = self.site(f"L{l}.attn_out", a)
            x = x + a
            h = F.relu(blk.fc1(blk.ln2(x)))
            h = self.site(f"L{l}.mlp_hidden", h)
            mo = self.site(f"L{l}.mlp_out", blk.drop(blk.fc2(h)))
            x = x + mo
            x = self.site(f"L{l}.resid_post", x)
        return self.lm_head(self.ln_f(x))

    def neuron_sites(self):
        return [f"L{l}.mlp_hidden" for l in range(self.n_layer)]

    def resid_sites(self):
        return [f"L{l}.resid_post" for l in range(self.n_layer)]
