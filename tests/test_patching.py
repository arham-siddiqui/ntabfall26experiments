import numpy as np
import pytest
import torch

from src.data.generator import GenConfig, make_counterfactual_scenario
from src.evaluation.causal import ScenarioChunk, answer_logits, atp_scores, eval_family, fit_rankings
from src.interpretability.patching import MultiLayer, families_for
from src.models import build_model

GEN = GenConfig()
VOCAB = GEN.vocab().size
SMALL = {
    "bdh": dict(arch="bdh", n_layer=2, n_embd=32, n_head=2, mlp_internal_dim_multiplier=8),
    "transformer": dict(arch="transformer", n_layer=2, d_model=32, n_head=4, d_ff=64),
    "linear_attention": dict(arch="linear_attention", n_layer=2, d_model=32, n_head=4, d_ff=64),
}


def _chunk(n=3, seed=0):
    rng = np.random.default_rng(seed)
    scs = []
    for i in range(n):
        sc = make_counterfactual_scenario(rng, GEN, n_pairs=3)
        sc["scenario_id"] = i
        scs.append(sc)
    return ScenarioChunk(scs, GEN, torch.device("cpu"))


def _model(arch):
    torch.manual_seed(0)
    return build_model(SMALL[arch], VOCAB).eval()


@pytest.mark.parametrize("arch", list(SMALL))
def test_zero_alpha_and_sham_are_identity(arch):
    m, ch = _model(arch), _chunk()
    T = ch.idx.shape[1]
    with torch.no_grad():
        base = answer_logits(m, ch.idx, ch.qpos)
        for fam in families_for(m, T):
            fam.setup(ch.o1, ch.c1)
            C = fam.n_components()
            for alpha, src in ((torch.zeros(ch.S, C), "cf"), (torch.ones(ch.S, C), "orig")):
                with m.patch(fam.patches(alpha.index_select(0, ch.sc_idx), src, ch.info_all)):
                    out = answer_logits(m, ch.idx, ch.qpos)
                fam.pop_norms()
                torch.testing.assert_close(out, base, rtol=1e-4, atol=1e-4, msg=f"{fam.name} L{fam.layer} {src}")


@pytest.mark.parametrize("arch,fname", [("bdh", "state_rows"), ("bdh", "kv_pos"), ("linear_attention", "state_rows"),
                                        ("linear_attention", "kv_pos"), ("transformer", "kv_head_pos"), ("transformer", "kv_pos")])
def test_whole_memory_patch_reproduces_counterfactual_run(arch, fname):
    """Patching the memory read by the query at every layer == running the counterfactual prefix."""
    m, ch = _model(arch), _chunk()
    T = ch.idx.shape[1]
    fams = [f for f in families_for(m, T) if f.name == fname]
    ml = MultiLayer(fams)
    with torch.no_grad():
        ml.setup(ch.o1, ch.c1)
        alpha = torch.ones(ch.S, ml.n_components())
        with m.patch(ml.patches(alpha.index_select(0, ch.sc_idx), "cf", ch.info_all)):
            out = answer_logits(m, ch.idx, ch.qpos)
        # counterfactual run on the same queries
        cf_idx = ch.idx.clone()
        for i, sc in enumerate(ch.sc):
            rows = (ch.sc_idx == i).nonzero().squeeze(1)
            cf_idx[rows, : len(sc["prefix_cf"])] = torch.tensor(sc["prefix_cf"])
        ref = answer_logits(m, cf_idx, ch.qpos)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_bdh_state_rows_vs_kvpos_equivalent_whole():
    m, ch = _model("bdh"), _chunk()
    T = ch.idx.shape[1]
    fams = families_for(m, T)
    a = [f for f in fams if f.name == "state_rows" and f.layer == 1][0]
    b = [f for f in fams if f.name == "kv_pos" and f.layer == 1][0]
    outs = []
    with torch.no_grad():
        for f in (a, b):
            f.setup(ch.o1, ch.c1)
            al = torch.ones(ch.S, f.n_components()).index_select(0, ch.sc_idx)
            with m.patch(f.patches(al, "cf", ch.info_all)):
                outs.append(answer_logits(m, ch.idx, ch.qpos))
            f.pop_norms()
    torch.testing.assert_close(outs[0], outs[1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("arch", list(SMALL))
def test_atp_and_eval_run(arch):
    m, ch = _model(arch), _chunk()
    T = ch.idx.shape[1]
    fam = families_for(m, T)[0]
    fitted = fit_rankings(m, fam, [ch])
    assert fitted["global_"].shape == (fam.n_components(),)
    with torch.no_grad():
        base = answer_logits(m, ch.idx, ch.qpos)
    rows = eval_family(m, fam, ch, fitted, [1, 2], np.random.default_rng(0), base)
    sham = [r for r in rows if r["method"] == "sham"]
    assert all(r["edit"] == r["base_edit"] and r["preserve"] == r["base_preserve"] for r in sham)
    whole = [r for r in rows if r["method"] == "whole"]
    assert len(whole) == ch.S
