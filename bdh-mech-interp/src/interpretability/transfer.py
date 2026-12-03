"""Phase 2: cross-model transfer of causal localization rules (Procedure 1: token-role rules).

A *token-role rule* is a set of cells (role, layer). Applied to a scenario, it selects the
memory entries (keys and values of every head, i.e. the ``kv_pos`` family) at every prefix
position whose role is in the rule, at the rule's layers. The selected entries are replaced by
the *same model's* entries from the donor (or counterfactual) prefix. No activation ever moves
between models: what transfers between models is the rule.

Roles are defined from the scenario structure only (never from model internals), relative to
the target fact (the changed write), in priority order:

  bos          beginning-of-sequence token
  tgt_write    WRITE token of the target fact
  tgt_key      key token of the target fact
  tgt_value    value token of the target fact
  post_tgt     the position right after the target value (next WRITE, a fill, or QUERY)
  post_other   a position right after a non-target value
  other_write  / other_key / other_value  tokens of non-target writes
  query_tok    the QUERY token (when not already post_tgt / post_other)
  fill         distractor fill tokens

Procedures (all deterministic given their inputs):
  greedy_discover      exact greedy forward selection of cells maximising selective edit success
                       (regime D reference; also used for source discovery)
  atp_prefix_discover  attribution-patching cell ranking + nested-prefix evaluation (target-only
                       few-shot discovery, condition J)
  source_init_calibrate  start from a source rule, adapt with a few target scenarios (condition I)
Selective edit success (SE) per scenario = target query returns the intended value AND every
non-target query is answered as well as at baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..evaluation.causal import ScenarioChunk, answer_logits
from .patching import MultiLayer, families_for

ROLES = ("bos", "tgt_write", "tgt_key", "tgt_value", "post_tgt", "post_other",
         "other_write", "other_key", "other_value", "query_tok", "fill")
RID = {r: i for i, r in enumerate(ROLES)}
SPLITS_FOR_DISCOVERY = ("disc", "calib", "dev")  # confirmation data may never be used to fit rules


def token_roles(sc: dict, T: int) -> np.ndarray:
    """Role id per position (T = query-row length); -1 for non-prefix positions."""
    P = len(sc["prefix_orig"])
    r = np.full(T, -1, dtype=np.int64)
    r[:P] = RID["fill"]
    r[P - 1] = RID["query_tok"]
    j = sc["changed"]
    for i, (kp, vp) in enumerate(zip(sc["key_pos"], sc["value_pos"])):
        if i != j:
            r[kp - 1], r[kp], r[vp] = RID["other_write"], RID["other_key"], RID["other_value"]
    for i, vp in enumerate(sc["value_pos"]):
        if i != j and vp + 1 < P:
            r[vp + 1] = RID["post_other"]
    tv = sc["value_pos"][j]
    if tv + 1 < P:
        r[tv + 1] = RID["post_tgt"]
    tk = sc["key_pos"][j]
    r[tk - 1], r[tk], r[tv] = RID["tgt_write"], RID["tgt_key"], RID["tgt_value"]
    r[0] = RID["bos"]
    return r


@dataclass(frozen=True)
class Rule:
    cells: frozenset  # of (role, layer)
    name: str = ""
    provenance: tuple = field(default=(), compare=False)  # ((key, value), ...) for logging

    def __len__(self):
        return len(self.cells)

    def spec(self) -> list:
        return sorted([list(c) for c in self.cells], key=lambda c: (c[1], RID[c[0]]))

    def with_cells(self, cells, name=None, **prov):
        p = dict(self.provenance)
        p.update(prov)
        return Rule(frozenset(cells), name or self.name, tuple(sorted(p.items())))

    def validate(self, n_layer: int):
        for role, l in self.cells:
            assert role in RID, role
            assert 0 <= l < n_layer, (role, l, n_layer)


def make_rule(cells, name="", **prov) -> Rule:
    return Rule(frozenset((str(r), int(l)) for r, l in cells), name, tuple(sorted(prov.items())))


def all_cells(n_layer: int) -> list:
    return [(r, l) for l in range(n_layer) for r in ROLES]


# ------------------------------------------------------------------ architecture-only heuristics
def heuristic_rules(n_layer: int) -> dict[str, Rule]:
    """Regime E: task-derived rules that use no source or target model information."""
    L = range(n_layer)
    upper = [l for l in L if (l + 0.5) / n_layer >= 0.5]
    return {
        "E1_value_all_layers": make_rule([("tgt_value", l) for l in L], "E1_value_all_layers", regime="E"),
        "E2_key_value_all_layers": make_rule([(r, l) for l in L for r in ("tgt_key", "tgt_value")], "E2_key_value_all_layers", regime="E"),
        "E3_value_upper_half": make_rule([("tgt_value", l) for l in upper], "E3_value_upper_half", regime="E"),
        "E4_write_span_all_layers": make_rule([(r, l) for l in L for r in ("tgt_write", "tgt_key", "tgt_value")], "E4_write_span_all_layers", regime="E"),
        # added after the dev round (Transformer dev rules used the token after the value); see PROTOCOL Section 10
        "E5_value_next_all_layers": make_rule([(r, l) for l in L for r in ("tgt_value", "post_tgt")], "E5_value_next_all_layers", regime="E", dev_informed=True),
    }


def control_rules(rule: Rule, n_layer: int, n_draws: int, seed: int) -> list[Rule]:
    """Count-matched random cells (C), layer-matched random roles (D), and the source rule with
    its roles (scrambled_roles) or its layers (scrambled_layers) randomly relabelled."""
    rng = np.random.default_rng(seed)
    pool = all_cells(n_layer)
    out = []
    k = len(rule)
    layers = [l for _, l in sorted(rule.cells)]
    roles = [r for r, _ in sorted(rule.cells)]
    for d in range(n_draws):
        pick = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        out.append(rule.with_cells([pool[i] for i in pick], f"C_random_cells#{d}", regime="control"))
        cells = set()
        for l in layers:  # layer-matched random roles (distinct cells)
            free = [r for r in ROLES if (r, l) not in cells]
            cells.add((free[rng.integers(len(free))], l))
        out.append(rule.with_cells(cells, f"D_random_layer_matched#{d}", regime="control"))
        out.append(rule.with_cells(_relabel(rule.cells, rng, n_layer, "role"), f"scrambled_roles#{d}", regime="control"))
        out.append(rule.with_cells(_relabel(rule.cells, rng, n_layer, "layer"), f"scrambled_layers#{d}", regime="control"))
    return out


def _relabel(cells, rng, n_layer: int, axis: str, tries: int = 100) -> set:
    """Apply a uniformly random bijection to one axis of every cell (roles over ROLES, or
    layers over range(n_layer)), keeping the other axis. Redrawn until the cell set changes
    (impossible only if the rule covers every value of that axis for its fixed coordinates)."""
    cells = set(cells)
    vals = list(ROLES) if axis == "role" else list(range(n_layer))
    out = cells
    for _ in range(tries):
        m = dict(zip(vals, (vals[i] for i in rng.permutation(len(vals)))))
        out = {(m[r], l) for r, l in cells} if axis == "role" else {(r, m[l]) for r, l in cells}
        if out != cells:
            break
    return out


# ------------------------------------------------------------------ evaluator
class Evaluator:
    """Evaluates token-role rules on one model with full cost accounting."""

    def __init__(self, model, gen_cfg, device, meter, n_pairs: int, spc: int = 16):
        self.model, self.gen_cfg, self.device, self.meter = model, gen_cfg, device, meter
        self.T = 1 + 3 * n_pairs + 1 + 1  # BOS + writes + QUERY + query key (no distractors)
        self.L = model.n_layer
        self.fam = MultiLayer([f for f in families_for(model, self.T) if f.name == "kv_pos"])
        assert self.fam.n_components() == self.L * self.T
        self.spc = spc

    def chunks(self, scenarios):
        for i in range(0, len(scenarios), self.spc):
            scs = scenarios[i : i + self.spc]
            ch = ScenarioChunk(scs, self.gen_cfg, self.device)
            assert ch.idx.shape[1] == self.T, (ch.idx.shape, self.T)
            ch.roles = torch.tensor(np.stack([token_roles(sc, self.T) for sc in scs]), device=self.device)
            yield ch

    def alpha(self, rule: Rule, ch) -> torch.Tensor:
        a = torch.zeros(ch.S, self.L, self.T, device=self.device)
        for role, l in rule.cells:
            a[:, l] += (ch.roles == RID[role]).float()
        return a.clamp_(max=1.0).reshape(ch.S, self.L * self.T)

    def _setup(self, ch, sources):
        b = dict(orig=ch.o1, cf=ch.c1, donor=ch.d1)
        self.fam.setup(ch.o1, ch.c1 if "cf" in sources else None, ch.d1 if "donor" in sources else None)
        for k in ("orig",) + tuple(s for s in ("cf", "donor") if s in sources):
            self.meter.forward(b[k]["idx"])

    def _check_split(self, scenarios, phase):
        if phase != "evaluation":
            bad = {sc.get("split") for sc in scenarios} - set(SPLITS_FOR_DISCOVERY)
            assert not bad, f"split(s) {bad} may not be used for {phase}"

    @torch.no_grad()
    def evaluate(self, rules: list[tuple], scenarios, phase: str, tag: str) -> dict:
        """rules: list of (key, Rule | "ones", source). Returns {key: per-scenario metric dict}."""
        self._check_split(scenarios, phase)
        sources = {s for _, _, s in rules}
        res: dict = {k: [] for k, _, _ in rules}
        with self.meter.track(phase):
            self.meter.touch(tag, [sc["scenario_id"] for sc in scenarios])
            for ch in self.chunks(scenarios):
                self._setup(ch, sources)
                base = answer_logits(self.model, ch.idx, ch.qpos)
                self.meter.forward(ch.idx)
                for key, rule, source in rules:
                    if isinstance(rule, Rule) and len(rule) == 0:
                        lg = base
                    else:
                        a = torch.ones(ch.S, self.L * self.T, device=self.device) if rule == "ones" else self.alpha(rule, ch)
                        with self.model.patch(self.fam.patches(a.index_select(0, ch.sc_idx), source, ch.info_all)):
                            lg = answer_logits(self.model, ch.idx, ch.qpos)
                        self.meter.intervention(ch.idx)
                    nrm = self.fam.pop_norms()
                    m = selective_metrics(ch, lg, base)
                    m["rel_norm"] = nrm.index_select(0, ch.tsel).cpu().numpy() if nrm is not None else np.zeros(ch.S)
                    m["scenario_id"] = np.array([sc["scenario_id"] for sc in ch.sc])
                    res[key].append(m)
        return {k: {f: np.concatenate([m[f] for m in v]) for f in v[0]} for k, v in res.items()}

    def se(self, rules, scenarios, phase, tag, source="donor") -> dict:
        r = self.evaluate([(n, rule, source) for n, rule in rules.items()], scenarios, phase, tag)
        return {n: float(v["se"].mean()) for n, v in r.items()}

    def atp_cell_scores(self, scenarios, phase, tag, source="donor") -> dict:
        """Mean AtP score of each (role, layer) cell: d[logit(intended) - logit(orig)]/d alpha."""
        self._check_split(scenarios, phase)
        tot = torch.zeros(len(ROLES), self.L, device=self.device)
        n = 0
        with self.meter.track(phase):
            self.meter.touch(tag, [sc["scenario_id"] for sc in scenarios])
            for ch in self.chunks(scenarios):
                self._setup(ch, {source})
                alpha = torch.zeros(ch.S, self.L * self.T, device=self.device, requires_grad=True)
                with torch.enable_grad(), self.model.patch(self.fam.patches(alpha, source, ch.info_one)):
                    lg = answer_logits(self.model, ch.o1["idx"], ch.o1["qpos"])
                    ar = torch.arange(ch.S, device=self.device)
                    t = ch.tsel
                    (g,) = torch.autograd.grad((lg[ar, ch.t_cf[t]] - lg[ar, ch.t_orig[t]]).sum(), alpha)
                self.meter.forward(ch.o1["idx"])
                self.meter.backward(ch.o1["idx"])
                self.fam.pop_norms()
                g = g.view(ch.S, self.L, self.T)
                for rid in range(len(ROLES)):
                    m = (ch.roles == rid).float()[:, None, :]  # (S,1,T)
                    tot[rid] += (g * m).sum((0, 2))
                n += ch.S
            self.meter.inspect(len(ROLES) * self.L)
        return {(ROLES[r], l): float(tot[r, l] / max(n, 1)) for r in range(len(ROLES)) for l in range(self.L)}


def selective_metrics(ch: ScenarioChunk, logits, base_logits) -> dict:
    pred, bpred = logits.argmax(-1), base_logits.argmax(-1)
    ar = torch.arange(len(pred), device=logits.device)
    S, tgt, nt = ch.S, ch.is_target, ~ch.is_target
    z = lambda: torch.zeros(S, device=logits.device)
    edit, lod, blod = z(), z(), z()
    edit[ch.sc_idx[tgt]] = (pred[tgt] == ch.t_cf[tgt]).float()
    lo = logits[ar, ch.t_cf] - logits[ar, ch.t_orig]
    blo = base_logits[ar, ch.t_cf] - base_logits[ar, ch.t_orig]
    lod[ch.sc_idx[tgt]] = lo[tgt]
    blod[ch.sc_idx[tgt]] = blo[tgt]
    ok = (pred == ch.t_orig).float()
    bok = (bpred == ch.t_orig).float()

    def nt_mean(x):
        s = z().index_add_(0, ch.sc_idx[nt], x[nt])
        c = z().index_add_(0, ch.sc_idx[nt], torch.ones_like(x[nt]))
        return s / c.clamp(min=1)

    pres, bpres = nt_mean(ok), nt_mean(bok)
    # non-target answer margin (correct logit minus best other logit): sensitive collateral
    def margin(lg):
        c = lg[ar, ch.t_orig]
        other = lg.clone()
        other[ar, ch.t_orig] = -float("inf")
        return c - other.max(-1).values

    mdrop = nt_mean(margin(base_logits) - margin(logits))
    lost = z().index_add_(0, ch.sc_idx[nt], ((bok - ok) > 0).float()[nt])
    se = edit * (lost == 0).float()
    out = dict(edit=edit, se=se, preserve=pres, base_preserve=bpres, collateral=bpres - pres,
               logodds=lod, base_logodds=blod, d_logodds=lod - blod, nt_margin_drop=mdrop)
    return {k: v.cpu().numpy() for k, v in out.items()}


# ------------------------------------------------------------------ discovery procedures
def present_cells(ev: Evaluator, scenarios) -> list:
    """Cells whose role occurs in at least one prefix of the given scenarios (no model calls)."""
    seen = set()
    for sc in scenarios:
        seen |= set(token_roles(sc, ev.T).tolist())
    return [(r, l) for (r, l) in all_cells(ev.L) if RID[r] in seen]


def greedy_discover(ev: Evaluator, scenarios, phase: str, tag: str, max_cells: int = 8,
                    min_gain: float = 0.005, start: Rule | None = None, name: str = "greedy",
                    prefilter_k: int | None = None) -> tuple[Rule, list]:
    """Greedy forward selection maximising mean SE on ``scenarios`` (donor source), every
    candidate scored by exact patching.

    prefilter_k: if set, the first step scores every present cell exactly; later steps only
    consider the ``prefilter_k`` cells ranked highest by that first step (SE, then mean
    d_logodds). None = full exact greedy over all cells at every step."""
    cur = set(start.cells) if start else set()
    cand = [c for c in present_cells(ev, scenarios) if c not in cur]
    best = ev.se({"cur": make_rule(cur)}, scenarios, phase, tag)["cur"] if cur else 0.0
    trace = [dict(step=0, cells=sorted(cur), se=best)]
    first = True
    while len(cur) < max_cells and cand:
        rules = [(i, make_rule(cur | {c}), "donor") for i, c in enumerate(cand)]
        res = ev.evaluate(rules, scenarios, phase, tag)
        scores = {i: float(v["se"].mean()) for i, v in res.items()}
        i = max(scores, key=lambda j: (scores[j], -j))  # same choice as exact greedy
        if scores[i] - best < min_gain:
            break
        chosen = cand[i]
        if first and prefilter_k is not None and len(cand) > prefilter_k + 1:
            # keep the chosen cell plus the prefilter_k best remaining cells (SE, then d_logodds, then order)
            dlo = {j: float(v["d_logodds"].mean()) for j, v in res.items()}
            keep = sorted((j for j in scores if j != i), key=lambda j: (-scores[j], -dlo[j], j))[:prefilter_k]
            cand = [cand[j] for j in sorted(keep + [i])]
            trace[0]["prefilter"] = sorted(c for c in cand if c != chosen)
        first = False
        cand.remove(chosen)
        cur.add(chosen)
        best = scores[i]
        trace.append(dict(step=len(trace), cells=sorted(cur), se=best))
    return make_rule(cur, name, n_scen=len(scenarios)), trace


def atp_prefix_discover(ev: Evaluator, scenarios, phase: str, tag: str, kmax: int = 12,
                        name: str = "atp_prefix") -> tuple[Rule, dict]:
    """Target-only few-shot discovery: rank cells by AtP on ``scenarios``, pick the best nested
    prefix (ties -> fewer cells) by SE on the same scenarios."""
    sc_ = ev.atp_cell_scores(scenarios, phase, tag)
    present = set(present_cells(ev, scenarios))
    order = sorted([c for c in sc_ if c in present], key=lambda c: -sc_[c])[:kmax]
    rules = {k: make_rule(order[:k]) for k in range(1, len(order) + 1)}
    se = ev.se(rules, scenarios, phase, tag)
    k = max(se, key=lambda j: (se[j], -j))
    return make_rule(order[:k], name, n_scen=len(scenarios)), dict(order=order, se=se)


def source_init_calibrate(ev: Evaluator, src: Rule, scenarios, phase: str, tag: str,
                          n_add: int = 4, n_prune: int = 2, name: str = "source_init") -> tuple[Rule, dict]:
    """Condition I: keep the source rule unless a small edit (add top target-AtP cells / drop the
    lowest-AtP source cells) scores strictly better on the calibration scenarios."""
    sc_ = ev.atp_cell_scores(scenarios, phase, tag)
    present = set(present_cells(ev, scenarios))
    adds = sorted([c for c in sc_ if c in present and c not in src.cells], key=lambda c: -sc_[c])[:n_add]
    drops = sorted(src.cells, key=lambda c: sc_.get(c, 0.0))[:n_prune]
    cands = {"src": set(src.cells)}
    for j in range(1, len(adds) + 1):
        cands[f"add{j}"] = set(src.cells) | set(adds[:j])
    for j in range(1, len(drops) + 1):
        if len(src) - j > 0:
            cands[f"drop{j}"] = set(src.cells) - set(drops[:j])
    se = ev.se({k: make_rule(v) for k, v in cands.items()}, scenarios, phase, tag)
    best = max(se, key=lambda k: (se[k] - (0 if k == "src" else 1e-9)))  # ties keep the source rule
    return src.with_cells(cands[best], name, n_scen=len(scenarios), choice=best), dict(se=se, choice=best)
