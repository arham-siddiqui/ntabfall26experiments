"""Component-level memory interventions with a single interface for all architectures.

Every intervention *family* defines, for one layer, a set of C components of the memory
prefix (everything before the query token) and a mixing operation

    M' = M + alpha (.) (M_src - M),     alpha in R^{B x C}

where M_src is the naturally occurring activation from the counterfactual prefix ("cf"),
the original prefix itself ("orig": sham patch), or zero ("zero": ablation). alpha in {0,1}
gives an actual patch of the selected components; the gradient of a metric w.r.t. alpha at
alpha = 0 gives attribution-patching (AtP) scores for every component at once.

Families (``native`` = architecture-specific memory, ``common`` = available for all):

  state_rows   native  BDH, linear attention. Rows of the exact recurrent memory state read
                       by the query: BDH S in R^{nh x N x D} (one row = synaptic memory of one
                       rotated neuron); linear attention (S, z) in R^{H x dh x dh}, R^{H x dh}.
  kv_head_pos  native  softmax / linear Transformer. KV-cache entries (head, position).
  kv_pos       common  Token-aligned KV-cache patch: all heads at one prefix position. For BDH
                       the query reads S' = sum_s K'_s^T V'_s built from the patched entries.
  write_neuron common  Neuron activations at the changed value-token position (BDH xy_sparse,
                       Transformer ReLU MLP hidden units); full forward recomputation.
  write_resid  common  Residual-stream dimensions at the changed value-token position.

state_rows / kv_* patches only change how the *query* reads the layer-l memory (prefix
positions are untouched), so one patched memory can be queried for every stored key to
measure collateral damage. write_* patches recompute all downstream positions.
"""

from __future__ import annotations

import torch

SOURCES = ("cf", "orig", "zero", "donor")


class Family:
    name: str
    kind: str  # "native" | "common"
    group_by: str = "key"  # how fitted (training-set) rankings are conditioned

    def __init__(self, model, layer: int):
        self.model, self.layer = model, layer
        self.src: dict[str, dict] = {}
        self.norms: list[torch.Tensor] = []

    # -- to implement
    def capture_names(self) -> list[str]:
        raise NotImplementedError

    def n_components(self) -> int:
        raise NotImplementedError

    def patches(self, alpha, source, info) -> dict:
        raise NotImplementedError

    # -- shared
    def setup(self, orig_batch, cf_batch, donor_batch=None):
        """Capture source activations from the counterfactual and original runs.

        Batches contain one sequence per scenario (all sources are prefix activations, which do
        not depend on the queried key); patches expand them to query rows via info["sc_idx"]."""
        m = self.model
        self.src = {}
        for key, b in (("cf", cf_batch), ("orig", orig_batch), ("donor", donor_batch)):
            if b is None:
                continue
            with torch.no_grad(), m.capture(self.capture_names()) as c:
                m(b["idx"], qpos=b["qpos"])
            self.src[key] = c

    def _source(self, name, source, like, info):
        if source == "zero":
            return torch.zeros_like(like)
        return self.src[source][name].index_select(0, info["sc_idx"])

    def _record(self, delta, base):
        self.norms.append((delta.flatten(1).norm(dim=1) / (base.flatten(1).norm(dim=1) + 1e-8)).detach())

    def pop_norms(self):
        out = torch.stack(self.norms).sum(0) if self.norms else None
        self.norms = []
        return out


# --------------------------------------------------------------------------- BDH / LA state
class BDHStateRows(Family):
    name, kind = "state_rows", "native"

    def capture_names(self):
        return [f"L{self.layer}.state"]

    def n_components(self):
        c = self.model.config
        return c.n_head * self.model.N

    def patches(self, alpha, source, info):
        nm = f"L{self.layer}.state"

        def fn(S):
            B, H, N, D = S.shape
            src = self._source(nm, source, S, info)
            d = alpha.view(B, H, N, 1) * (src - S)
            self._record(d, S)
            return S + d

        return {nm: fn}


class LAStateRows(Family):
    name, kind = "state_rows", "native"

    def capture_names(self):
        return [f"L{self.layer}.state", f"L{self.layer}.state_z"]

    def n_components(self):
        return self.model.config.n_head * self.model.dh

    def patches(self, alpha, source, info):
        ns, nz = f"L{self.layer}.state", f"L{self.layer}.state_z"

        def fs(S):
            B, H, K, Vd = S.shape
            d = alpha.view(B, H, K, 1) * (self._source(ns, source, S, info) - S)
            self._record(d, S)
            return S + d

        def fz(z):
            B, H, K = z.shape
            return z + alpha.view(B, H, K) * (self._source(nz, source, z, info) - z)

        return {ns: fs, nz: fz}


# --------------------------------------------------------------------------- KV families
class _TransformerKV(Family):
    group_by = "slot"
    per_head = True

    def capture_names(self):
        return [f"L{self.layer}.attn_k", f"L{self.layer}.attn_v"]

    def n_components(self):
        H = self.model.config.n_head
        return (H if self.per_head else 1) * self.T

    def _alpha4(self, alpha, B, H, T, qpos):
        a = alpha.view(B, H if self.per_head else 1, T, 1)
        pm = (torch.arange(T, device=alpha.device)[None, :] < qpos[:, None]).float()  # prefix only
        return a * pm[:, None, :, None]

    def patches(self, alpha, source, info):
        l = self.layer
        cur: dict = {}

        def stash(name):
            def f(x):
                cur[name] = x
                return x

            return f

        def heads(o):
            q, k, v = cur["q"], cur["k"], cur["v"]
            B, H, T, dh = k.shape
            qpos = info["qpos"]
            a = self._alpha4(alpha, B, H, T, qpos)
            dk = a * (self._source(f"L{l}.attn_k", source, k, info) - k)
            dv = a * (self._source(f"L{l}.attn_v", source, v, info) - v)
            self._record(torch.cat([dk, dv], -1), torch.cat([k, v], -1) * (torch.arange(T, device=k.device) < qpos[:, None])[:, None, :, None])
            yq = self.model.readout(q, k + dk, v + dv, qpos)
            bidx = torch.arange(B, device=o.device)[:, None].expand(B, H)
            hidx = torch.arange(H, device=o.device)[None, :].expand(B, H)
            return o.index_put((bidx, hidx, qpos[:, None].expand(B, H)), yq)

        return {f"L{l}.attn_q": stash("q"), f"L{l}.attn_k": stash("k"), f"L{l}.attn_v": stash("v"), f"L{l}.attn_heads": heads}


class KVHeadPos(_TransformerKV):
    name, kind, per_head = "kv_head_pos", "native", True


class KVPos(_TransformerKV):
    name, kind, per_head = "kv_pos", "common", False


class BDHKVPos(Family):
    """Token-aligned patch of BDH's (KR, V) entries; the query reads S' = sum_{s<q} K'_s^T V'_s."""

    name, kind, group_by = "kv_pos", "common", "slot"

    def capture_names(self):
        return [f"L{self.layer}.attn_k", f"L{self.layer}.attn_v"]

    def n_components(self):
        return self.T

    def patches(self, alpha, source, info):
        l = self.layer
        cur: dict = {}

        def sk(x):
            cur["k"] = x
            return x

        def sv(x):
            cur["v"] = x
            return x

        def state(S):
            K, V = cur["k"], cur["v"][:, 0]  # (B,nh,T,N), (B,T,D)
            B, H, T, N = K.shape
            qpos = info["qpos"]
            pm = (torch.arange(T, device=K.device)[None, :] < qpos[:, None]).float()
            a = alpha.view(B, T) * pm
            Ks = self._source(f"L{l}.attn_k", source, K, info)
            Vs = self._source(f"L{l}.attn_v", source, cur["v"], info)[:, 0]
            K2 = K + a[:, None, :, None] * (Ks - K)
            V2 = V + a[:, :, None] * (Vs - V)
            S2 = torch.einsum("bhtn,btd->bhnd", K2 * pm[:, None, :, None], V2)
            self._record(S2 - S, S)
            return S2

        return {f"L{l}.attn_k": sk, f"L{l}.attn_v": sv, f"L{l}.state": state}


# --------------------------------------------------------------------------- write-position
class WritePosition(Family):
    """Mix activations at the changed value-token position (per-example position)."""

    group_by = "key"

    def __init__(self, model, layer, site, name):
        super().__init__(model, layer)
        self.site_name, self.name, self.kind = f"L{layer}.{site}", name, "common"

    def capture_names(self):
        return [self.site_name]

    def _view(self, x, pos):
        """Return (B, C) activations at per-example positions and a writer."""
        B = x.shape[0]
        bidx = torch.arange(B, device=x.device)
        if x.dim() == 4:  # BDH (B, H, T, F)
            return x[bidx, :, pos, :].reshape(B, -1)
        return x[bidx, pos, :]

    def _write(self, x, pos, vals):
        B = x.shape[0]
        bidx = torch.arange(B, device=x.device)
        if x.dim() == 4:
            H, F = x.shape[1], x.shape[3]
            hidx = torch.arange(H, device=x.device)[None, :].expand(B, H)
            return x.index_put((bidx[:, None].expand(B, H), hidx, pos[:, None].expand(B, H)), vals.view(B, H, F))
        return x.index_put((bidx, pos), vals)

    def n_components(self):
        return self.C

    def patches(self, alpha, source, info):
        nm = self.site_name
        pos = info["write_pos"]

        def fn(x):
            cur = self._view(x, pos)
            src = torch.zeros_like(cur) if source == "zero" else self._view(self.src[source][nm].index_select(0, info["sc_idx"]), pos)
            d = alpha * (src - cur)
            self._record(d, cur)
            return self._write(x, pos, cur + d)

        return {nm: fn}


def families_for(model, T: int) -> list[Family]:
    """All intervention families for every layer of ``model`` (T = sequence length)."""
    fams: list[Family] = []
    arch = model.arch
    for l in range(model.n_layer):
        if arch == "bdh":
            f = BDHStateRows(model, l)
            fams.append(f)
            f = BDHKVPos(model, l)
            f.T = T
            fams.append(f)
            w = WritePosition(model, l, "xy_sparse", "write_neuron")
            w.C = model.config.n_head * model.N
            fams.append(w)
            w = WritePosition(model, l, "resid_post", "write_resid")
            w.C = model.config.n_embd
            fams.append(w)
        else:
            if arch == "linear_attention":
                fams.append(LAStateRows(model, l))
            f = KVHeadPos(model, l)
            f.T = T
            fams.append(f)
            f = KVPos(model, l)
            f.T = T
            fams.append(f)
            w = WritePosition(model, l, "mlp_hidden", "write_neuron")
            w.C = model.config.d_ff
            fams.append(w)
            w = WritePosition(model, l, "resid_post", "write_resid")
            w.C = model.config.d_model
            fams.append(w)
    return fams


class MultiLayer(Family):
    """Apply the same-named family at every layer simultaneously (whole-state positive control)."""

    def __init__(self, fams: list[Family]):
        super().__init__(fams[0].model, -1)
        self.fams = fams
        self.name, self.kind, self.group_by = fams[0].name + "_all_layers", fams[0].kind, fams[0].group_by

    def capture_names(self):
        return [n for f in self.fams for n in f.capture_names()]

    def setup(self, ob, cb, db=None):
        super().setup(ob, cb, db)
        for f in self.fams:
            f.src = {k: {n: v[n] for n in f.capture_names()} for k, v in self.src.items()}

    def n_components(self):
        return sum(f.n_components() for f in self.fams)

    def patches(self, alpha, source, info):
        out, i = {}, 0
        for f in self.fams:
            c = f.n_components()
            out.update(f.patches(alpha[:, i : i + c], source, info))
            i += c
        return out

    def pop_norms(self):
        ns = [f.pop_norms() for f in self.fams]
        ns = [n for n in ns if n is not None]
        return torch.stack(ns).mean(0) if ns else None
