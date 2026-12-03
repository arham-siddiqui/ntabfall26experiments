import numpy as np
import pytest
import torch

from src.data.generator import BenchmarkConfig, GenConfig, build_phase2_cf, make_counterfactual_scenario
from src.evaluation.discovery_cost import CostMeter
from src.interpretability.transfer import (
    RID, ROLES, Evaluator, all_cells, atp_prefix_discover, control_rules, greedy_discover,
    heuristic_rules, make_rule, source_init_calibrate, token_roles,
)
from src.models import build_model

SMALL = {
    "bdh": dict(arch="bdh", n_layer=3, n_embd=32, n_head=4, mlp_internal_dim_multiplier=16),
    "transformer": dict(arch="transformer", n_layer=2, d_model=32, n_head=4, d_ff=64),
}


def _split(n=24, n_pairs=4, split="disc", seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        sc = make_counterfactual_scenario(rng, GenConfig(), n_pairs)
        sc["scenario_id"], sc["split"] = i, split
        out.append(sc)
    return out


def _ev(arch, n_pairs=4):
    torch.manual_seed(0)
    m = build_model(SMALL[arch], GenConfig().vocab().size).eval()
    return Evaluator(m, GenConfig(), "cpu", CostMeter(), n_pairs, spc=8)


def test_token_roles_structure():
    for sc in _split(50):
        T = len(sc["prefix_orig"]) + 1
        r = token_roles(sc, T)
        j = sc["changed"]
        assert r[sc["value_pos"][j]] == RID["tgt_value"] and r[sc["key_pos"][j]] == RID["tgt_key"]
        assert r[sc["key_pos"][j] - 1] == RID["tgt_write"] and r[0] == RID["bos"] and r[-1] == -1
        assert (r[:-1] >= 0).all()
        assert (r == RID["tgt_value"]).sum() == 1 and (r == RID["post_tgt"]).sum() == 1
        assert (r == RID["other_value"]).sum() == sc["n_pairs"] - 1


def test_phase2_splits_disjoint_and_tagged():
    d = build_phase2_cf(BenchmarkConfig(), 4, sizes=dict(confirm=50, calib=50, disc=30, dev=20))
    keys = {k: {tuple(s["prefix_orig"]) + tuple(s["prefix_cf"]) for s in v} for k, v in d.items()}
    names = list(keys)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            assert not keys[names[a]] & keys[names[b]]
    assert all(s["split"] == k for k, v in d.items() for s in v)
    d2 = build_phase2_cf(BenchmarkConfig(), 4, sizes=dict(confirm=50, calib=10, disc=5, dev=5))
    assert [s["prefix_orig"] for s in d2["confirm"]] == [s["prefix_orig"] for s in d["confirm"]]


@pytest.mark.parametrize("arch", list(SMALL))
def test_rule_alpha_and_controls(arch):
    ev = _ev(arch)
    scs = _split(8)
    ch = next(ev.chunks(scs))
    r = make_rule([("tgt_value", 0), ("tgt_key", ev.L - 1)])
    a = ev.alpha(r, ch).view(ch.S, ev.L, ev.T)
    assert a.sum() == 2 * ch.S
    for i, sc in enumerate(scs):
        assert a[i, 0, sc["value_pos"][sc["changed"]]] == 1 and a[i, ev.L - 1, sc["key_pos"][sc["changed"]]] == 1
    assert a[:, :, -1].sum() == 0  # the query position is never patched
    full = make_rule(all_cells(ev.L))
    af = ev.alpha(full, ch).view(ch.S, ev.L, ev.T)
    assert (af[:, :, :-1] == 1).all()
    for h in heuristic_rules(ev.L).values():
        h.validate(ev.L)
    cs = control_rules(r, ev.L, 3, seed=1)
    assert len(cs) == 12 and all(len(c) == len(r) for c in cs)
    for c in cs:
        c.validate(ev.L)
        if c.name.startswith(("D_", "scrambled_roles")):
            assert sorted(l for _, l in c.cells) == sorted(l for _, l in r.cells)
        if c.name.startswith("scrambled_layers"):
            assert sorted(x for x, _ in c.cells) == sorted(x for x, _ in r.cells)
        if c.name.startswith("scrambled"):
            assert c.cells != r.cells
    # a single-role rule (the dev-round failure case) must still be changed by both scrambles
    one = make_rule([("tgt_value", l) for l in range(1, ev.L)])
    for c in control_rules(one, ev.L, 5, seed=2):
        if c.name.startswith("scrambled"):
            assert c.cells != one.cells and len(c) == len(one)


@pytest.mark.parametrize("arch", list(SMALL))
def test_sham_none_whole(arch):
    ev = _ev(arch)
    scs = _split(8, split="confirm")
    full = make_rule(all_cells(ev.L))
    res = ev.evaluate([("none", make_rule([]), "donor"), ("sham", full, "orig"), ("ones_sham", "ones", "orig"),
                       ("whole_cf", full, "cf"), ("ones_cf", "ones", "cf")], scs, "evaluation", "t")
    assert (res["none"]["collateral"] == 0).all() and (res["sham"]["collateral"] == 0).all()
    np.testing.assert_allclose(res["sham"]["d_logodds"], 0, atol=1e-5)  # readout recomputation: float noise only
    np.testing.assert_allclose(res["ones_sham"]["d_logodds"], 0, atol=1e-5)
    np.testing.assert_allclose(res["whole_cf"]["logodds"], res["ones_cf"]["logodds"], atol=1e-4)
    # hooks are cleaned up: an unpatched forward still equals the baseline
    ch = next(ev.chunks(scs))
    with torch.no_grad():
        a = ev.model(ch.idx, qpos=ch.qpos)
    assert ev.model._patches == {} and ev.model._cache is None
    with torch.no_grad():
        torch.testing.assert_close(a, ev.model(ch.idx, qpos=ch.qpos))


def test_confirmation_split_cannot_be_used_for_discovery():
    ev = _ev("transformer")
    with pytest.raises(AssertionError):
        greedy_discover(ev, _split(8, split="confirm"), "target_adaptation", "x", max_cells=1)
    with pytest.raises(AssertionError):
        ev.atp_cell_scores(_split(8, split="confirm"), "source_discovery", "x")


@pytest.mark.parametrize("arch", list(SMALL))
def test_discovery_procedures_and_accounting(arch):
    ev = _ev(arch)
    scs = _split(16)
    rule, trace = greedy_discover(ev, scs, "source_discovery", "s", max_cells=2, min_gain=-1.0)
    assert len(rule) == 2 and len(trace) == 3
    c = ev.meter.c["source_discovery"]
    n_chunks = 2
    n_cand = len([x for x in all_cells(ev.L)])
    # step 1 evaluates every present cell, step 2 all but one; each eval = one intervention per chunk
    from src.interpretability.transfer import present_cells
    P = len(present_cells(ev, scs))
    assert c.interventions == n_chunks * (P + P - 1)
    # forward passes: per evaluate() call and chunk: orig + donor setup + baseline (3) + interventions
    assert c.forward_passes == 2 * n_chunks * 3 + c.interventions
    assert c.backward_passes == 0 and len(c.scenarios) == 16
    r2, info = atp_prefix_discover(ev, scs[:8], "target_adaptation", "t", kmax=3)
    t = ev.meter.c["target_adaptation"]
    assert t.backward_passes == 1 and t.interventions == len(info["se"])
    r3, info3 = source_init_calibrate(ev, rule, scs[:8], "target_adaptation", "t")
    assert info3["choice"] in info3["se"]
    assert ev.meter.c["evaluation"].forward_passes == 0


@pytest.mark.parametrize("arch", list(SMALL))
def test_greedy_prefilter(arch):
    """Prefiltered greedy: identical to exact when k covers all cells; always the same first
    pick as exact greedy; later steps only score the k kept cells."""
    from src.interpretability.transfer import present_cells
    ev = _ev(arch)
    scs = _split(16)
    exact, tr_e = greedy_discover(ev, scs, "source_discovery", "e", max_cells=3, min_gain=-1.0)
    P = len(present_cells(ev, scs))
    full, _ = greedy_discover(ev, scs, "source_discovery", "f", max_cells=3, min_gain=-1.0, prefilter_k=P)
    assert full.cells == exact.cells
    k = 2
    before = ev.meter.c["source_discovery"].interventions
    pf, tr_p = greedy_discover(ev, scs, "source_discovery", "p", max_cells=3, min_gain=-1.0, prefilter_k=k)
    assert tr_p[1]["cells"] == tr_e[1]["cells"]
    assert len(tr_p[0]["prefilter"]) == k and len(pf) == 3
    # step 1 scores all P cells; steps 2 and 3 score k and k-1 remaining candidates (2 chunks each)
    assert ev.meter.c["source_discovery"].interventions - before == 2 * (P + k + k - 1)
