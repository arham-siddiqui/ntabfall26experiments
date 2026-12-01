"""Phase 2: functional causal signatures of one trained model (H1, mechanistic reproducibility).

All signatures are computed on confirmation scenarios, with the model's own matched
counterfactual (cf) activations as the patch source. No fitting is involved. Components are
described by functional role, not by raw index, so signatures are comparable across seeds.

  cells          single (token role, layer) cell of the token-aligned memory (kv_pos):
                 normalised log-odds effect  d_logodds(cell) / d_logodds(all memory)
  roles          one token role at every layer (token-role locality)
  write_resid    residual stream at the target value token after layer l (write locality)
  state          the layer's whole native memory: BDH / LA state rows, Transformer KV cache
                 (state locality: is the fact readable from layer l's accumulated memory)
  read           attention/memory read-out at the query position of layer l, target query only
                 (read locality); ``read_ablation`` zero-ablates it (necessity)
"""

from __future__ import annotations

import numpy as np
import torch

from ..evaluation.causal import ScenarioChunk, answer_logits
from .patching import WritePosition, families_for
from .transfer import ROLES, Evaluator, all_cells, make_rule, present_cells, selective_metrics


@torch.no_grad()
def family_effect(model, fam, scenarios, gen_cfg, device, meter, source="cf", target_only=False, spc=16):
    out = []
    with meter.track("evaluation"):
        for i in range(0, len(scenarios), spc):
            ch = ScenarioChunk(scenarios[i : i + spc], gen_cfg, device)
            fam.setup(ch.o1, ch.c1, ch.d1 if source == "donor" else None)
            for b in (ch.o1, ch.c1):
                meter.forward(b["idx"])
            C = fam.n_components()
            if target_only:  # rows = target-key queries only (read-out sites are query specific)
                idx, qpos = ch.o1["idx"], ch.o1["qpos"]
                info = dict(ch.info_one, write_pos=qpos) if isinstance(fam, WritePosition) and fam.site_name.endswith("attn_out") else ch.info_one
                base = answer_logits(model, idx, qpos)
                with model.patch(fam.patches(torch.ones(ch.S, C, device=device), source, info)):
                    lg = answer_logits(model, idx, qpos)
                meter.intervention(idx)
                fam.pop_norms()
                t = ch.tsel
                out.append(dict(edit=(lg.argmax(-1) == ch.t_cf[t]).float().cpu().numpy(),
                                retain=(lg.argmax(-1) == ch.t_orig[t]).float().cpu().numpy(),
                                base_retain=(base.argmax(-1) == ch.t_orig[t]).float().cpu().numpy(),
                                d_logodds=((lg[:, ch.t_cf[t]].diagonal() - lg[:, ch.t_orig[t]].diagonal())
                                           - (base[:, ch.t_cf[t]].diagonal() - base[:, ch.t_orig[t]].diagonal())).cpu().numpy()))
            else:
                base = answer_logits(model, ch.idx, ch.qpos)
                with model.patch(fam.patches(torch.ones(ch.S, C, device=device).index_select(0, ch.sc_idx), source, ch.info_all)):
                    lg = answer_logits(model, ch.idx, ch.qpos)
                meter.intervention(ch.idx)
                fam.pop_norms()
                out.append(selective_metrics(ch, lg, base))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def model_signature(model, scenarios, gen_cfg, device, meter, n_pairs) -> dict:
    """Returns a nested dict of per-model causal-effect profiles (means over scenarios)."""
    L = model.n_layer
    ev = Evaluator(model, gen_cfg, device, meter, n_pairs)
    cells = present_cells(ev, scenarios)
    rules = [("all", make_rule(all_cells(L)), "cf")]
    rules += [(f"cell|{r}|{l}", make_rule([(r, l)]), "cf") for r, l in cells]
    rules += [(f"role|{r}", make_rule([(r, l) for l in range(L)]), "cf") for r in ROLES if (r, 0) in cells]
    res = ev.evaluate(rules, scenarios, "evaluation", "signature")
    full = float(res["all"]["d_logodds"].mean())
    sig: dict = {"n_layer": L, "arch": model.arch, "whole_d_logodds": full, "cells": {}, "roles": {}}
    for k, v in res.items():
        if k == "all":
            continue
        kind, *rest = k.split("|")
        entry = dict(edit=float(v["edit"].mean()), se=float(v["se"].mean()),
                     norm_effect=float(v["d_logodds"].mean() / full) if abs(full) > 1e-6 else float("nan"))
        if kind == "cell":
            sig["cells"][f"{rest[0]}|{rest[1]}"] = entry
        else:
            sig["roles"][rest[0]] = entry
    fams = families_for(model, ev.T)
    native = "state_rows" if model.arch in ("bdh", "linear_attention") else "kv_head_pos"
    sig["state"], sig["write_resid"], sig["read"], sig["read_ablation"] = [], [], [], []
    for l in range(L):
        f = next(f for f in fams if f.name == native and f.layer == l)
        sig["state"].append(float(family_effect(model, f, scenarios, gen_cfg, device, meter)["edit"].mean()))
        f = next(f for f in fams if f.name == "write_resid" and f.layer == l)
        sig["write_resid"].append(float(family_effect(model, f, scenarios, gen_cfg, device, meter)["edit"].mean()))
        r = WritePosition(model, l, "attn_out", "read_out")
        r.C = _attn_out_dim(model)
        e = family_effect(model, r, scenarios, gen_cfg, device, meter, target_only=True)
        sig["read"].append(float(e["edit"].mean()))
        a = family_effect(model, r, scenarios, gen_cfg, device, meter, source="zero", target_only=True)
        sig["read_ablation"].append(float((a["base_retain"] - a["retain"]).mean()))
    return sig


def _attn_out_dim(model) -> int:
    c = model.config
    return c.n_head * c.n_embd if model.arch == "bdh" else c.d_model  # BDH read-out is per head (B, nh, T, D)
