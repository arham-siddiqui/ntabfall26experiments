import numpy as np

from src.data.generator import (
    BenchmarkConfig,
    GenConfig,
    build_benchmark,
    build_cf_benchmark,
    collate,
    make_counterfactual_scenario,
    make_sequence,
    scenario_queries,
)


def _answer_by_replay(tokens, V):
    """Ground truth by replaying the WRITE events (independent of generator bookkeeping)."""
    mem = {}
    for i, t in enumerate(tokens[:-2]):
        if t == V.WRITE:
            mem[tokens[i + 1]] = tokens[i + 2]
    assert tokens[-2] == V.QUERY
    return mem[tokens[-1]]


def small_cfg(**kw):
    base = dict(n_train=600, n_val=100, n_test=100, n_heldout=60, n_cf_train=40, n_cf_val=20, n_cf_test=20)
    base.update(kw)
    return BenchmarkConfig(**base)


def test_targets_match_replay_all_tasks():
    cfg = GenConfig()
    V = cfg.vocab()
    rng = np.random.default_rng(0)
    for task, kw in [
        ("recall", dict()),
        ("overwrite", dict(n_overwrites=2)),
        ("interference", dict(n_distractors=6)),
        ("overwrite_interference", dict(n_overwrites=2, n_distractors=6)),
    ]:
        for n in (2, 4, 8, 16):
            for _ in range(50):
                ex = make_sequence(rng, cfg, n_pairs=n, task=task, **kw)
                assert ex["target"] == _answer_by_replay(ex["tokens"], V)
                assert ex["qpos"] == len(ex["tokens"]) - 1
                assert ex["tokens"][ex["target_pos"]] == ex["target"]
                assert ex["distance"] == ex["qpos"] - ex["target_pos"]


def test_overwrite_changes_answer():
    cfg = GenConfig(overwrite_query_prob=1.0)
    V = cfg.vocab()
    rng = np.random.default_rng(1)
    for _ in range(100):
        ex = make_sequence(rng, cfg, n_pairs=4, n_overwrites=1, task="overwrite")
        assert ex["query_overwritten"]
        toks = ex["tokens"]
        writes = [toks[i + 2] for i in range(len(toks) - 2) if toks[i] == V.WRITE and toks[i + 1] == toks[-1]]
        assert len(writes) >= 2 and writes[-1] == ex["target"] and writes[-2] != ex["target"]


def test_splits_disjoint_and_deterministic():
    cfg = small_cfg()
    a = build_benchmark(cfg)
    b = build_benchmark(cfg)
    for k in a:
        assert [e["tokens"] for e in a[k]] == [e["tokens"] for e in b[k]]
    sets = {k: {tuple(e["tokens"]) for e in v} for k, v in a.items()}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (sets[names[i]] & sets[names[j]]), (names[i], names[j])
    c = build_benchmark(small_cfg(seed=1))
    assert [e["tokens"] for e in c["train"]] != [e["tokens"] for e in a["train"]]


def test_kv_holdout():
    cfg = small_cfg()
    data = build_benchmark(cfg)
    V = cfg.gen.vocab()
    mod = cfg.gen.kv_holdout_mod

    def pairs(toks):
        return [(V.key_index(toks[i + 1]), V.value_index(toks[i + 2])) for i in range(len(toks) - 2) if toks[i] == V.WRITE]

    for split in ("train", "val", "test", "heldout_length", "heldout_composition"):
        for e in data[split]:
            assert all((k + v) % mod != 0 for k, v in pairs(e["tokens"]))
    for e in data["heldout_kv"]:
        k, v = e["query_key"], V.value_index(e["target"])
        assert (k + v) % mod == 0


def test_heldout_length_longer():
    data = build_benchmark(small_cfg())
    assert min(e["n_distractors"] for e in data["heldout_length"]) > max(e["n_distractors"] for e in data["train"])
    assert all(e["task"] == "overwrite_interference" for e in data["heldout_composition"])
    assert not any(e["task"] == "overwrite_interference" for e in data["train"])


def test_counterfactual_pairs():
    cfg = GenConfig()
    V = cfg.vocab()
    rng = np.random.default_rng(2)
    for n_d in (0, 3):
        sc = make_counterfactual_scenario(rng, cfg, n_pairs=4, n_distractors=n_d)
        o, c = sc["prefix_orig"], sc["prefix_cf"]
        assert len(o) == len(c)
        diff = [i for i in range(len(o)) if o[i] != c[i]]
        assert diff == [sc["value_pos"][sc["changed"]]]
        qo = scenario_queries(sc, cfg, "orig")
        qc = scenario_queries(sc, cfg, "cf")
        for a, b in zip(qo, qc):
            assert a["target"] == _answer_by_replay(a["tokens"], V)
            assert b["target"] == _answer_by_replay(b["tokens"], V)
            assert (a["target"] != b["target"]) == a["is_target_key"]


def test_cf_splits_disjoint():
    cf = build_cf_benchmark(small_cfg())
    s = {k: {tuple(x["prefix_orig"]) for x in v} for k, v in cf.items()}
    assert not (s["cf_train"] & s["cf_test"])
    assert not (s["cf_val"] & s["cf_test"])


def test_collate_right_pads():
    cfg = GenConfig()
    rng = np.random.default_rng(3)
    exs = [make_sequence(rng, cfg, n_pairs=n) for n in (2, 8)]
    b = collate(exs)
    assert b["idx"].shape == (2, len(exs[1]["tokens"]))
    assert b["idx"][0, b["qpos"][0]] == exs[0]["tokens"][-1]
    assert (b["idx"][0, b["qpos"][0] + 1 :] == 0).all()


def test_donor_prefix():
    from src.data.generator import make_donor_prefix

    cfg = GenConfig()
    V = cfg.vocab()
    rng = np.random.default_rng(5)
    for _ in range(50):
        sc = make_counterfactual_scenario(rng, cfg, n_pairs=4)
        d = make_donor_prefix(sc, cfg, rng)
        assert len(d) == len(sc["prefix_orig"])
        for i, p in enumerate(sc["value_pos"]):
            if i == sc["changed"]:
                assert d[p] == V.value(sc["values_cf"][i])  # target gets the counterfactual value
            else:
                assert d[p] != sc["prefix_orig"][p]  # every unrelated memory differs
        others = [j for j in range(len(d)) if j not in sc["value_pos"]]
        assert all(d[j] == sc["prefix_orig"][j] for j in others)
