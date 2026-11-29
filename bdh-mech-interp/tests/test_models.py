import importlib.util
import pathlib

import pytest
import torch

from src.models import build_model
from src.models.hooks import prefix_mask

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMALL = {
    "bdh": dict(arch="bdh", n_layer=3, n_embd=32, n_head=4, mlp_internal_dim_multiplier=16),
    "transformer": dict(arch="transformer", n_layer=2, d_model=32, n_head=4, d_ff=64),
    "linear_attention": dict(arch="linear_attention", n_layer=2, d_model=32, n_head=4, d_ff=64),
}
V = 40


def _inputs(B=3, T=17, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(1, V, (B, T), generator=g)
    qpos = torch.tensor([T - 1, T - 5, 6])[:B]
    return idx, qpos


def _load_upstream():
    spec = importlib.util.spec_from_file_location("bdh_upstream", ROOT / "third_party/bdh_upstream/bdh.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bdh_matches_upstream():
    up = _load_upstream()
    c = SMALL["bdh"]
    ucfg = up.BDHConfig(n_layer=c["n_layer"], n_embd=c["n_embd"], n_head=c["n_head"],
                        mlp_internal_dim_multiplier=c["mlp_internal_dim_multiplier"], vocab_size=V, dropout=0.0)
    torch.manual_seed(0)
    ref = up.BDH(ucfg).eval()
    ours = build_model(c, V).eval()
    missing, unexpected = ours.load_state_dict(ref.state_dict(), strict=True)
    idx, qpos = _inputs()
    with torch.no_grad():
        a, _ = ref(idx)
        b = ours(idx)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch", list(SMALL))
def test_instrumentation_is_identity(arch):
    torch.manual_seed(0)
    m = build_model(SMALL[arch], V).eval()
    idx, qpos = _inputs()
    with torch.no_grad():
        base = m(idx, qpos=qpos)
        with m.capture(["*"]) as cache:
            cap = m(idx, qpos=qpos)
        with m.patch({f"L{l}.resid_pre": (lambda x: x) for l in range(m.n_layer)}):
            pat = m(idx, qpos=qpos)
    assert len(cache) > 5
    torch.testing.assert_close(base, cap, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(base, pat, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch", ["bdh", "linear_attention"])
def test_recurrent_state_equivalence(arch):
    """Reading out the reconstructed state at qpos reproduces the parallel attention output."""
    torch.manual_seed(0)
    m = build_model(SMALL[arch], V).eval()
    idx, qpos = _inputs()
    names = [f"L{l}.attn_out" for l in range(m.n_layer)]
    with torch.no_grad():
        with m.capture(names) as par:
            out_par = m(idx)  # no qpos -> pure upstream parallel path
        with m.capture(names + [f"L{l}.state" for l in range(m.n_layer)]) as rec:
            out_rec = m(idx, qpos=qpos)
    torch.testing.assert_close(out_par, out_rec, rtol=1e-4, atol=1e-5)
    for n in names:
        torch.testing.assert_close(par[n], rec[n], rtol=1e-4, atol=1e-5)
    # explicit recurrence check for one layer: S_{t+1} = S_t + k_t^T v_t
    assert rec["L0.state"].shape[0] == idx.shape[0]


def test_bdh_state_explicit_recurrence():
    torch.manual_seed(0)
    m = build_model(SMALL["bdh"], V).eval()
    idx, _ = _inputs(B=1, T=12)
    with torch.no_grad():
        states = []
        for t in range(1, 12):
            with m.capture(["L1.state", "L1.attn_k", "L1.attn_v"]) as c:
                m(idx, qpos=torch.tensor([t]))
            states.append(c["L1.state"])
        for t in range(1, len(states)):
            k = c["L1.attn_k"][0, :, t]  # nh, N  (rotated key at position t)
            v = c["L1.attn_v"][0, 0, t]  # D
            torch.testing.assert_close(states[t], states[t - 1] + torch.einsum("hn,d->hnd", k, v)[None], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("arch", ["bdh", "linear_attention"])
def test_state_patch_changes_only_query_position(arch):
    torch.manual_seed(0)
    m = build_model(SMALL[arch], V).eval()
    idx, qpos = _inputs()
    with torch.no_grad():
        base = m(idx, qpos=qpos)
        with m.patch({"L1.state": lambda s: torch.zeros_like(s)}):
            pat = m(idx, qpos=qpos)
    B, T, _ = base.shape
    changed = (base - pat).abs().amax(-1) > 1e-6
    for b in range(B):
        assert changed[b, qpos[b]]
        assert not changed[b, : qpos[b]].any()  # prefix untouched (later positions may change)


@pytest.mark.parametrize("arch", list(SMALL))
def test_causal_and_right_padding(arch):
    torch.manual_seed(0)
    m = build_model(SMALL[arch], V).eval()
    idx, _ = _inputs(B=1, T=12)
    idx2 = idx.clone()
    idx2[0, 8:] = 0
    with torch.no_grad():
        a, b = m(idx), m(idx2)
    torch.testing.assert_close(a[:, :8], b[:, :8], rtol=1e-5, atol=1e-5)
