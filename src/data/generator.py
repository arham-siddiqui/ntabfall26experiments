"""Procedural synthetic memory benchmark with known ground-truth memory dependencies.

Every example is a token sequence

    <s> W k v W k v ... [f ...] Q k_query

and the model must predict the value most recently written to ``k_query`` at the final
position (``qpos``). Loss/accuracy are computed only at that position.

Tasks (all special cases of :func:`make_sequence`):
    A  recall                  distinct keys, no overwrites, no distractors
    B  overwrite               some keys are re-written with a new value later
    C  interference            filler tokens are inserted between the target write and the query
       overwrite_interference  B + C combined (held out from training: task-composition split)
    D  counterfactual pairs    see :func:`make_counterfactual_scenario`

Unseen key/value combinations: pairs with (key + value) % kv_holdout_mod == 0 never occur in
training, validation, or iid test data; the ``heldout_kv`` split forces the queried pair to be
one of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .vocab import Vocab


@dataclass
class GenConfig:
    n_keys: int = 24
    n_values: int = 16
    n_fill: int = 8
    kv_holdout_mod: int = 5  # 0 disables the unseen-combination holdout
    overwrite_query_prob: float = 0.5

    def vocab(self) -> Vocab:
        return Vocab(n_keys=self.n_keys, n_values=self.n_values, n_fill=self.n_fill)


def _allowed_values(cfg: GenConfig, key: int, heldout: bool = False) -> np.ndarray:
    vals = np.arange(cfg.n_values)
    if cfg.kv_holdout_mod <= 0:
        return vals
    forbidden = (key + vals) % cfg.kv_holdout_mod == 0
    return vals[forbidden] if heldout else vals[~forbidden]


def _sample_value(rng, cfg, key, exclude=None, heldout=False) -> int:
    vals = _allowed_values(cfg, key, heldout)
    if exclude is not None:
        vals = vals[vals != exclude]
    return int(rng.choice(vals))


def make_sequence(
    rng: np.random.Generator,
    cfg: GenConfig,
    n_pairs: int,
    n_overwrites: int = 0,
    n_distractors: int = 0,
    task: str = "recall",
    heldout_kv: bool = False,
) -> dict[str, Any]:
    V = cfg.vocab()
    keys = rng.choice(cfg.n_keys, size=n_pairs, replace=False)
    # events: ("w", key, value) or ("f", fill_id)
    events: list[tuple] = [("w", int(k), _sample_value(rng, cfg, int(k))) for k in keys]

    overwritten: set[int] = set()
    for _ in range(n_overwrites):
        writes = [i for i, e in enumerate(events) if e[0] == "w"]
        i = int(rng.choice(writes))
        k = events[i][1]
        cur = [e[2] for e in events if e[0] == "w" and e[1] == k][-1]
        new_v = _sample_value(rng, cfg, k, exclude=cur)
        pos = int(rng.integers(i + 1, len(events) + 1))
        events.insert(pos, ("w", k, new_v))
        overwritten.add(k)

    # choose query key
    if overwritten and rng.random() < cfg.overwrite_query_prob:
        qk = int(rng.choice(sorted(overwritten)))
    else:
        qk = int(rng.choice(keys))

    if heldout_kv:
        # force the final write of the query key to be an unseen (key, value) combination
        last = max(i for i, e in enumerate(events) if e[0] == "w" and e[1] == qk)
        events[last] = ("w", qk, _sample_value(rng, cfg, qk, heldout=True))

    # distractors go between the query key's final write and the query
    last_target = max(i for i, e in enumerate(events) if e[0] == "w" and e[1] == qk)
    for _ in range(n_distractors):
        pos = int(rng.integers(last_target + 1, len(events) + 1))
        events.insert(pos, ("f", int(rng.integers(cfg.n_fill))))

    toks = [V.BOS]
    target_pos = -1
    target = -1
    for e in events:
        if e[0] == "w":
            toks += [V.WRITE, V.key(e[1]), V.value(e[2])]
            if e[1] == qk:
                target_pos, target = len(toks) - 1, V.value(e[2])
        else:
            toks.append(V.fill(e[1]))
    toks += [V.QUERY, V.key(qk)]
    qpos = len(toks) - 1
    n_writes_after = sum(
        1 for e in events[last_target + 1 :] if e[0] == "w"
    )
    return dict(
        tokens=toks,
        target=target,
        qpos=qpos,
        task=task,
        n_pairs=n_pairs,
        n_overwrites=n_overwrites,
        n_distractors=n_distractors,
        query_key=qk,
        query_overwritten=qk in overwritten,
        target_pos=target_pos,
        distance=qpos - target_pos,
        writes_after_target=n_writes_after,
    )


TASK_DEFAULTS = {
    "recall": dict(n_overwrites=[0], n_distractors=[0]),
    "overwrite": dict(n_overwrites=[1, 2], n_distractors=[0]),
    "interference": dict(n_overwrites=[0], n_distractors=[2, 4, 8]),
    "overwrite_interference": dict(n_overwrites=[1, 2], n_distractors=[2, 4, 8]),
}


def generate_split(
    rng: np.random.Generator,
    cfg: GenConfig,
    n: int,
    mixture: list[dict],
    seen: set,
    heldout_kv: bool = False,
    max_tries_factor: int = 50,
) -> list[dict]:
    """Generate ``n`` unique examples from a task mixture; ``seen`` enforces cross-split disjointness."""
    weights = np.array([m.get("weight", 1.0) for m in mixture], dtype=float)
    weights /= weights.sum()
    out: list[dict] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > max_tries_factor * n:
            raise RuntimeError(f"could not generate {n} unique examples (got {len(out)})")
        m = mixture[int(rng.choice(len(mixture), p=weights))]
        task = m["task"]
        d = {**TASK_DEFAULTS[task], **m}
        ex = make_sequence(
            rng,
            cfg,
            n_pairs=int(rng.choice(d["n_pairs"])),
            n_overwrites=int(rng.choice(d["n_overwrites"])),
            n_distractors=int(rng.choice(d["n_distractors"])),
            task=task,
            heldout_kv=heldout_kv,
        )
        key = tuple(ex["tokens"])
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    return out


# ---------------------------------------------------------------------------- Task D
def make_counterfactual_scenario(
    rng: np.random.Generator, cfg: GenConfig, n_pairs: int, n_distractors: int = 0
) -> dict[str, Any]:
    """Matched original/counterfactual memory prefixes differing in exactly one stored value."""
    V = cfg.vocab()
    keys = [int(k) for k in rng.choice(cfg.n_keys, size=n_pairs, replace=False)]
    vals = [_sample_value(rng, cfg, k) for k in keys]
    j = int(rng.integers(n_pairs))
    cf_vals = list(vals)
    cf_vals[j] = _sample_value(rng, cfg, keys[j], exclude=vals[j])

    fills = sorted(int(rng.integers(0, n_pairs + 1)) for _ in range(n_distractors))
    fill_ids = [int(rng.integers(cfg.n_fill)) for _ in range(n_distractors)]

    def build(vs):
        toks = [V.BOS]
        value_pos, key_pos = [], []
        fi = 0
        for i, (k, v) in enumerate(zip(keys, vs)):
            while fi < len(fills) and fills[fi] == i:
                toks.append(V.fill(fill_ids[fi]))
                fi += 1
            toks += [V.WRITE, V.key(k), V.value(v)]
            key_pos.append(len(toks) - 2)
            value_pos.append(len(toks) - 1)
        while fi < len(fills):
            toks.append(V.fill(fill_ids[fi]))
            fi += 1
        toks.append(V.QUERY)
        return toks, key_pos, value_pos

    orig, key_pos, value_pos = build(vals)
    cf, _, _ = build(cf_vals)
    return dict(
        prefix_orig=orig,
        prefix_cf=cf,
        keys=keys,
        values_orig=vals,
        values_cf=cf_vals,
        changed=j,
        key_pos=key_pos,
        value_pos=value_pos,
        n_pairs=n_pairs,
        n_distractors=n_distractors,
    )


def generate_cf_split(rng, cfg, n, n_pairs_choices, n_distractor_choices, seen) -> list[dict]:
    out = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 50 * n:
            raise RuntimeError("could not generate unique counterfactual scenarios")
        sc = make_counterfactual_scenario(
            rng, cfg, int(rng.choice(n_pairs_choices)), int(rng.choice(n_distractor_choices))
        )
        key = tuple(sc["prefix_orig"]) + (-1,) + tuple(sc["prefix_cf"])
        if key in seen:
            continue
        seen.add(key)
        sc["scenario_id"] = len(out)
        out.append(sc)
    return out


def make_donor_prefix(sc: dict, cfg: GenConfig, rng: np.random.Generator) -> list[int]:
    """A natural prefix with the same keys/positions in which the changed key holds its
    counterfactual value and EVERY other key holds a different value than in the original.
    Patching from this donor transplants unrelated memories too, so collateral damage becomes
    measurable (with the matched counterfactual it is trivially zero)."""
    V = cfg.vocab()
    toks = list(sc["prefix_orig"])
    for i, (k, v, p) in enumerate(zip(sc["keys"], sc["values_orig"], sc["value_pos"])):
        nv = sc["values_cf"][i] if i == sc["changed"] else _sample_value(rng, cfg, k, exclude=v)
        toks[p] = V.value(nv)
    return toks


def scenario_queries(sc: dict, cfg: GenConfig, which: str = "orig") -> list[dict]:
    """One query example per stored key, over the original or counterfactual prefix."""
    V = cfg.vocab()
    prefix = sc["prefix_orig"] if which == "orig" else sc["prefix_cf"]
    vals = sc["values_orig"] if which == "orig" else sc["values_cf"]
    out = []
    for i, (k, v) in enumerate(zip(sc["keys"], vals)):
        toks = prefix + [V.key(k)]
        out.append(
            dict(
                tokens=toks,
                target=V.value(v),
                target_orig=V.value(sc["values_orig"][i]),
                target_cf=V.value(sc["values_cf"][i]),
                qpos=len(toks) - 1,
                is_target_key=(i == sc["changed"]),
                key_slot=i,
                key=k,
                scenario_id=sc.get("scenario_id", -1),
                n_pairs=sc["n_pairs"],
            )
        )
    return out


# ---------------------------------------------------------------------------- datasets
@dataclass
class BenchmarkConfig:
    seed: int = 0
    gen: GenConfig = field(default_factory=GenConfig)
    n_train: int = 30000
    n_val: int = 2000
    n_test: int = 2000
    n_heldout: int = 1000
    train_mixture: list = field(
        default_factory=lambda: [
            {"task": "recall", "weight": 0.5, "n_pairs": [2, 4, 8, 16]},
            {"task": "overwrite", "weight": 0.25, "n_pairs": [2, 4, 8]},
            {"task": "interference", "weight": 0.25, "n_pairs": [2, 4, 8]},
        ]
    )
    heldout: dict = field(
        default_factory=lambda: {
            "heldout_length": [
                {"task": "interference", "n_pairs": [4, 8], "n_distractors": [16, 24]}
            ],
            "heldout_composition": [{"task": "overwrite_interference", "n_pairs": [4, 8]}],
            "heldout_kv": [{"task": "recall", "n_pairs": [2, 4, 8, 16]}],
        }
    )
    # counterfactual scenarios (Task D)
    n_cf_train: int = 1000
    n_cf_val: int = 300
    n_cf_test: int = 300
    cf_n_pairs: list = field(default_factory=lambda: [4])
    cf_n_distractors: list = field(default_factory=lambda: [0])

    @classmethod
    def from_dict(cls, d: dict) -> "BenchmarkConfig":
        d = dict(d or {})
        gen = GenConfig(**d.pop("gen", {}))
        return cls(gen=gen, **d)


def build_benchmark(cfg: BenchmarkConfig) -> dict[str, list[dict]]:
    """Deterministically build all splits. Splits are pairwise disjoint at the sequence level."""
    rng = np.random.default_rng(cfg.seed)
    seen: set = set()
    data = {}
    # generate evaluation splits first so they are never "used up" by train collisions
    data["test"] = generate_split(rng, cfg.gen, cfg.n_test, cfg.train_mixture, seen)
    data["val"] = generate_split(rng, cfg.gen, cfg.n_val, cfg.train_mixture, seen)
    for name, mixture in cfg.heldout.items():
        data[name] = generate_split(
            rng, cfg.gen, cfg.n_heldout, mixture, seen, heldout_kv=(name == "heldout_kv")
        )
    data["train"] = generate_split(rng, cfg.gen, cfg.n_train, cfg.train_mixture, seen)
    return data


def build_cf_benchmark(cfg: BenchmarkConfig) -> dict[str, list[dict]]:
    rng = np.random.default_rng(cfg.seed + 10_000)
    seen: set = set()
    out = {}
    for split, n in (("cf_test", cfg.n_cf_test), ("cf_val", cfg.n_cf_val), ("cf_train", cfg.n_cf_train)):
        out[split] = generate_cf_split(
            rng, cfg.gen, n, cfg.cf_n_pairs, cfg.cf_n_distractors, seen
        )
    return out


def collate(examples: list[dict], pad: int = 0) -> dict[str, torch.Tensor]:
    T = max(len(e["tokens"]) for e in examples)
    idx = torch.full((len(examples), T), pad, dtype=torch.long)
    for i, e in enumerate(examples):
        idx[i, : len(e["tokens"])] = torch.tensor(e["tokens"])
    return dict(
        idx=idx,
        target=torch.tensor([e["target"] for e in examples], dtype=torch.long),
        qpos=torch.tensor([e["qpos"] for e in examples], dtype=torch.long),
    )


def batches(examples: list[dict], batch_size: int, shuffle_rng: np.random.Generator | None = None):
    order = np.arange(len(examples))
    if shuffle_rng is not None:
        shuffle_rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        yield [examples[j] for j in order[i : i + batch_size]]


# ---------------------------------------------------------------------------- Phase 2 splits
PHASE2_SPLITS = (("confirm", 300), ("calib", 500), ("disc", 200), ("dev", 200))


def build_phase2_cf(cfg: BenchmarkConfig, n_pairs: int, n_distractors: int = 0,
                    sizes: dict | None = None) -> dict[str, list[dict]]:
    """Phase-2 counterfactual scenario splits for one task setting, disjoint from each other and
    from the Phase-1 cf_train/cf_val/cf_test scenarios.

      disc     source-model rule discovery (and full target discovery, regime D)
      calib    target-model few-shot calibration pool (regimes C/I and J)
      dev      source-side selection of fixed hyper-parameters (never used on targets)
      confirm  frozen evaluation set for every reported transfer number

    The confirmation split is generated first so that it never depends on the sizes of the
    other splits."""
    sizes = {**dict(PHASE2_SPLITS), **(sizes or {})}
    seen: set = set()
    for split in build_cf_benchmark(cfg).values():  # exclude every Phase-1 scenario
        for sc in split:
            seen.add(tuple(sc["prefix_orig"]) + (-1,) + tuple(sc["prefix_cf"]))
    rng = np.random.default_rng(cfg.seed + 20_000 + 97 * n_pairs + 13 * n_distractors)
    out = {}
    for split, _ in PHASE2_SPLITS:
        out[split] = generate_cf_split(rng, cfg.gen, sizes[split], [n_pairs], [n_distractors], seen)
        for sc in out[split]:
            sc["split"] = split
    return out
