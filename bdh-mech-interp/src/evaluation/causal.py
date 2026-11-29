"""Phase 4: causal memory interventions on matched original/counterfactual scenarios.

Protocol per scenario (Task D): the original and counterfactual prefixes differ in one stored
value. For every intervention we patch memory components of the *original* prefix (before the
query token) towards the counterfactual (or original = sham, or zero = ablation), then query
every stored key with the same patched memory:

  edit       target-key query returns the counterfactual value
  retain     target-key query still returns the original value
  preserve   fraction of non-target keys still answered correctly
  collateral baseline preserve - patched preserve
  logodds    change in [logit(cf value) - logit(orig value)] on the target query

Component selection (ranking) methods:
  random        uniformly random components (per scenario)
  fit_global    mean attribution-patching (AtP) score over training scenarios
  fit_group     mean AtP over training scenarios with the same changed key (or slot, for
                position-indexed families)
  example       AtP computed on the evaluated pair itself (uses the model + the counterfactual
                prefix, never the labels)
Budgets/settings are chosen on cf_val and reported on cf_test (see report generation).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from ..data.generator import collate, make_donor_prefix, scenario_queries
from ..interpretability.patching import MultiLayer, families_for


def budgets_for(C: int, mode: str = "fine") -> list[int]:
    if mode == "coarse":
        return [k for k in (1, 4, 16, 64, 256, 1024, 4096, 16384) if k < C] + [C]
    b, k = [], 1
    while k < C:
        b.append(k)
        k = k * 2 if k < 64 else k * 4
    b.append(C)
    return b


class ScenarioChunk:
    """All queries (orig prefix + each key) for a set of scenarios, plus one-per-scenario batches."""

    def __init__(self, scenarios, gen_cfg, device):
        self.sc = scenarios
        S = len(scenarios)
        rows_o, rows_c, sc_idx = [], [], []
        for i, sc in enumerate(scenarios):
            qo = scenario_queries(sc, gen_cfg, "orig")
            qc = scenario_queries(sc, gen_cfg, "cf")
            rows_o += qo
            rows_c += qc
            sc_idx += [i] * len(qo)
        self.rows = rows_o
        ob, cb = collate(rows_o), collate(rows_c)
        self.idx = ob["idx"].to(device)
        self.qpos = ob["qpos"].to(device)
        self.t_orig = torch.tensor([r["target_orig"] for r in rows_o], device=device)
        self.t_cf = torch.tensor([r["target_cf"] for r in rows_o], device=device)
        self.is_target = torch.tensor([r["is_target_key"] for r in rows_o], device=device)
        self.sc_idx = torch.tensor(sc_idx, device=device)
        wp = [sc["value_pos"][sc["changed"]] for sc in scenarios]
        self.key_pos1 = torch.tensor([sc["key_pos"][sc["changed"]] for sc in scenarios], device=device)
        self.value_pos1 = torch.tensor(wp, device=device)
        self.write_pos = torch.tensor(wp, device=device)[self.sc_idx]
        # one sequence per scenario: the target-key query (sources and AtP use these)
        tsel = self.is_target.nonzero().squeeze(1)
        assert len(tsel) == S
        self.tsel = tsel
        self.o1 = dict(idx=self.idx[tsel], qpos=self.qpos[tsel])
        self.c1 = dict(idx=cb["idx"].to(device)[tsel], qpos=cb["qpos"].to(device)[tsel])
        # donor: target key -> cf value, all other keys -> different values (deterministic per scenario)
        d_idx = self.o1["idx"].clone()
        for i, sc in enumerate(scenarios):
            dp = make_donor_prefix(sc, gen_cfg, np.random.default_rng(1_000_003 + 7919 * sc.get("scenario_id", i)))
            d_idx[i, : len(dp)] = torch.tensor(dp, device=device)
        self.d1 = dict(idx=d_idx, qpos=self.o1["qpos"])
        self.info_all = dict(qpos=self.qpos, sc_idx=self.sc_idx, write_pos=self.write_pos)
        self.info_one = dict(qpos=self.qpos[tsel], sc_idx=torch.arange(S, device=device), write_pos=self.write_pos[tsel])
        self.changed_key = np.array([sc["keys"][sc["changed"]] for sc in scenarios])
        self.changed_slot = np.array([sc["changed"] for sc in scenarios])
        self.S = S

    def groups(self, group_by):
        return self.changed_key if group_by == "key" else self.changed_slot


def aligned_alpha(fam, ch: ScenarioChunk, with_key: bool) -> torch.Tensor | None:
    """Token-aligned selection: the changed write's value (and key) token positions, all heads."""
    if isinstance(fam, MultiLayer):
        parts = [aligned_alpha(f, ch, with_key) for f in fam.fams]
        return None if any(p is None for p in parts) else torch.cat(parts, 1)
    if fam.name not in ("kv_pos", "kv_head_pos"):
        return None
    T = fam.T
    a = torch.zeros(ch.S, T, device=ch.idx.device)
    ar = torch.arange(ch.S, device=a.device)
    a[ar, ch.value_pos1] = 1.0
    if with_key:
        a[ar, ch.key_pos1] = 1.0
    if fam.name == "kv_head_pos":
        a = a[:, None, :].expand(ch.S, fam.model.config.n_head, T).reshape(ch.S, -1)
    return a


def answer_logits(model, idx, qpos):
    B = idx.shape[0]
    return model(idx, qpos=qpos)[torch.arange(B, device=idx.device), qpos].float()


def scenario_metrics(ch: ScenarioChunk, logits) -> dict[str, np.ndarray]:
    pred = logits.argmax(-1)
    ar = torch.arange(len(pred), device=logits.device)
    lo = (logits[ar, ch.t_cf] - logits[ar, ch.t_orig])
    S = ch.S
    tgt = ch.is_target
    edit = torch.zeros(S, device=logits.device)
    retain = torch.zeros(S, device=logits.device)
    lod = torch.zeros(S, device=logits.device)
    edit[ch.sc_idx[tgt]] = (pred[tgt] == ch.t_cf[tgt]).float()
    retain[ch.sc_idx[tgt]] = (pred[tgt] == ch.t_orig[tgt]).float()
    lod[ch.sc_idx[tgt]] = lo[tgt]
    nt = ~tgt
    pres_sum = torch.zeros(S, device=logits.device).index_add_(0, ch.sc_idx[nt], (pred[nt] == ch.t_orig[nt]).float())
    cnt = torch.zeros(S, device=logits.device).index_add_(0, ch.sc_idx[nt], torch.ones(int(nt.sum()), device=logits.device))
    pres = pres_sum / cnt.clamp(min=1)
    return {k: v.cpu().numpy() for k, v in dict(edit=edit, retain=retain, preserve=pres, logodds=lod).items()}


def atp_scores(model, fam, ch: ScenarioChunk, source: str = "cf") -> torch.Tensor:
    """d[logit(cf) - logit(orig)] / d alpha at alpha=0 on the target query, per component."""
    C = fam.n_components()
    alpha = torch.zeros(ch.S, C, device=ch.idx.device, requires_grad=True)
    with torch.enable_grad(), model.patch(fam.patches(alpha, source, ch.info_one)):
        lg = answer_logits(model, ch.o1["idx"], ch.o1["qpos"])
        ar = torch.arange(ch.S, device=lg.device)
        t = ch.tsel
        metric = (lg[ar, ch.t_cf[t]] - lg[ar, ch.t_orig[t]]).sum()
        (g,) = torch.autograd.grad(metric, alpha)
    fam.pop_norms()
    return g.detach()


def topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    S, C = scores.shape
    k = min(k, C)
    idx = scores.topk(k, dim=1).indices
    return torch.zeros(S, C, device=scores.device).scatter_(1, idx, 1.0)


def fit_rankings(model, fam, chunks: list[ScenarioChunk]) -> dict:
    """Training-set AtP: global mean and per-group mean component scores."""
    tot, n = None, 0
    per_group: dict = {}
    for ch in chunks:
        fam.setup(ch.o1, ch.c1)
        g = atp_scores(model, fam, ch).cpu()
        tot = g.sum(0) if tot is None else tot + g.sum(0)
        n += ch.S
        for grp, row in zip(ch.groups(fam.group_by), g):
            s, c = per_group.get(int(grp), (0, 0))
            per_group[int(grp)] = (s + row, c + 1)
    glob = tot / n
    return dict(global_=glob, group={k: s / c for k, (s, c) in per_group.items()})


ALL_PARTS = ("controls", "budgets", "donor")


@torch.no_grad()
def eval_family(model, fam, ch: ScenarioChunk, fitted, budgets, rng, base_logits, parts=ALL_PARTS):
    """Run intervention conditions for one family on one chunk. Returns list of row dicts.

    parts: "controls" (sham, whole, whole ablation, token-aligned), "budgets" (top-k by each
    ranking method + random + targeted ablation, source = matched counterfactual), "donor"
    (whole / top-k / random patches from the donor prefix, where collateral is measurable)."""
    dev = ch.idx.device
    C = fam.n_components()
    out = []
    fam.setup(ch.o1, ch.c1, ch.d1 if "donor" in parts else None)
    base = scenario_metrics(ch, base_logits)

    def run(alpha_sc, source, method, budget):
        alpha = alpha_sc.index_select(0, ch.sc_idx)
        with model.patch(fam.patches(alpha, source, ch.info_all)):
            lg = answer_logits(model, ch.idx, ch.qpos)
        norms = fam.pop_norms()
        nrm = norms.index_select(0, ch.tsel).cpu().numpy() if norms is not None else np.full(ch.S, np.nan)
        m = scenario_metrics(ch, lg)
        for i in range(ch.S):
            out.append(dict(
                method=method, source=source, budget=budget, frac=budget / C,
                scenario_id=ch.sc[i]["scenario_id"], edit=m["edit"][i], retain=m["retain"][i],
                preserve=m["preserve"][i], logodds=m["logodds"][i],
                base_edit=base["edit"][i], base_retain=base["retain"][i], base_preserve=base["preserve"][i],
                base_logodds=base["logodds"][i], rel_norm=nrm[i], C=C,
            ))

    ones = torch.ones(ch.S, C, device=dev)
    groups = ch.groups(fam.group_by)
    g_glob = fitted["global_"].to(dev)[None].expand(ch.S, C)
    g_grp = torch.stack([fitted["group"].get(int(g), fitted["global_"]) for g in groups]).to(dev)
    if "controls" in parts:
        run(ones, "orig", "sham", C)
        run(ones, "cf", "whole", C)
        run(ones, "zero", "whole_ablation", C)
        for nm, wk in (("aligned_value", False), ("aligned_key_value", True)):
            a = aligned_alpha(fam, ch, wk)
            if a is not None:
                run(a, "cf", nm, int(a[0].sum().item()))
                run(a, "zero", nm + "_ablation", int(a[0].sum().item()))
    if "budgets" in parts and budgets:
        ex_scores = atp_scores(model, fam, ch)  # (S, C)
        for k in budgets:
            if k >= C:
                continue
            run(topk_mask(ex_scores, k), "cf", "example", k)
            run(topk_mask(g_glob, k), "cf", "fit_global", k)
            run(topk_mask(g_grp, k), "cf", "fit_group", k)
            rnd = torch.from_numpy(rng.random((ch.S, C))).float().to(dev)
            run(topk_mask(rnd, k), "cf", "random", k)
            run(topk_mask(ex_scores, k), "zero", "example_ablation", k)
    if "donor" in parts:
        run(ones, "donor", "whole_donor", C)
        a = aligned_alpha(fam, ch, True)
        if a is not None:
            run(a, "donor", "aligned_key_value_donor", int(a[0].sum().item()))
        if budgets:
            d_scores = atp_scores(model, fam, ch, "donor")
            for k in budgets:
                if k >= C:
                    continue
                run(topk_mask(d_scores, k), "donor", "example_donor", k)
                run(topk_mask(g_grp, k), "donor", "fit_group_donor", k)
                rnd = torch.from_numpy(rng.random((ch.S, C))).float().to(dev)
                run(topk_mask(rnd, k), "donor", "random_donor", k)
    return out


def run_interventions(model, arch, seed, cf_data, gen_cfg, device, cfg, log=print) -> pd.DataFrame:
    """cfg keys: scenarios_per_batch, n_fit, n_cf_val, n_cf_test, families (names or null),
    layers ("all" | "multi_only"), parts_single / parts_multi (subsets of ALL_PARTS),
    budget_mode ("fine" | "coarse")."""
    spc = cfg.get("scenarios_per_batch", 16)
    n_fit = cfg.get("n_fit", 500)
    rng = np.random.default_rng(cfg.get("seed", 0))
    T = len(cf_data["cf_test"][0]["prefix_orig"]) + 1
    bmode = cfg.get("budget_mode", "fine")
    parts_single = tuple(cfg.get("parts_single", ALL_PARTS))
    parts_multi = tuple(cfg.get("parts_multi", ALL_PARTS))

    def chunks(split, n=None):
        scs = cf_data[split][:n] if n else cf_data[split]
        return [ScenarioChunk(scs[i : i + spc], gen_cfg, device) for i in range(0, len(scs), spc)]

    fit_chunks = chunks("cf_train", n_fit)
    eval_chunks = {s: chunks(s, cfg.get(f"n_{s}")) for s in ("cf_val", "cf_test")}
    base_logits = {
        s: [answer_logits(model, ch.idx, ch.qpos) for ch in chs] for s, chs in eval_chunks.items()
    }
    fams = families_for(model, T)
    only = cfg.get("families")
    if only:
        fams = [f for f in fams if f.name in only]
    by_name: dict = {}
    for f in fams:
        by_name.setdefault(f.name, []).append(f)
    multi = [MultiLayer(fs) for n, fs in by_name.items() if n in ("state_rows", "kv_pos", "kv_head_pos", "write_resid")]
    if cfg.get("layers", "all") == "multi_only":
        fams = []
    jobs = [(f, parts_single) for f in fams if parts_single] + [(m, parts_multi) for m in multi if parts_multi]

    rows = []
    for fam, parts in jobs:
        t0 = time.time()
        C = fam.n_components()
        budgets = budgets_for(C, bmode)
        needs_fit = "budgets" in parts or "donor" in parts
        fitted = fit_rankings(model, fam, fit_chunks) if needs_fit else dict(global_=torch.zeros(C), group={})
        for split, chs in eval_chunks.items():
            for ch, bl in zip(chs, base_logits[split]):
                for r in eval_family(model, fam, ch, fitted, budgets, rng, bl, parts):
                    r.update(arch=arch, seed=seed, split=split, family=fam.name, kind=fam.kind, layer=fam.layer)
                    rows.append(r)
        log(f"[interv] {arch} seed{seed} {fam.name} L{fam.layer} C={C} parts={','.join(parts)} done in {time.time() - t0:.1f}s")
    return pd.DataFrame(rows)
