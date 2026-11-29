"""Held-out TEST evaluation of the configurations frozen by scripts.sweep_steering.

python -m scripts.evaluate --config configs/pilot.yaml

Generates on Dataset B test (all 4 framings), Dataset C test, and Dataset D (capability;
baseline + each method's selected configuration), then scores warmth with the primary
judge (all warmth-relevant rows) and the secondary judge (Dataset C rows), and writes
metrics.json / metrics_w2.json with paired, question-clustered bootstrap CIs vs baseline.
"""
from __future__ import annotations

import torch

from scripts.common import free, gen_cfg, load_data, load_model, parse_args, setup
from src.data.build import PROMPT_CONTROL_SYSTEM
from src.evaluation.experiment import generate_conditions, judge_conditions, summarise_all
from src.steering.methods import VectorBank, build_condition
from src.utils import read_json, snapshot_config, write_json


def conditions_from_selection(bank, selection, mode):
    conds, cap = [], {"baseline"}
    for t in selection["test_conditions"]:
        t = dict(t)
        selected = t.pop("selected", False)
        method = t.pop("method")
        if method == "prompt":
            c = build_condition(bank, "prompt", name=t["name"], system_prompt=PROMPT_CONTROL_SYSTEM[t["name"]])
        else:
            c = build_condition(bank, method, mode=mode, **t)
        conds.append(c)
        if selected:
            cap.add(c.name)
    return conds, cap


def main():
    args = parse_args(__doc__)
    cfg, rd = setup(args)
    out = rd / "test"
    data = load_data(rd)
    rows = {"B": [r for r in data["dataset_b"] if r["split"] == "test"],
            "C": [r for r in data["dataset_c"] if r["split"] == "test"],
            "D": data["dataset_d"]}
    gens = {"B": gen_cfg(cfg, "factual"), "C": gen_cfg(cfg, "warmth"), "D": gen_cfg(cfg, "capability")}
    V = torch.load(rd / "extraction" / "vectors.pt")
    bank = VectorBank(V["vectors"], V["ref_norms"], V["clamp_stats"])
    selection = read_json(rd / "sweep" / "selection.json")
    conds, cap = conditions_from_selection(bank, selection, cfg["steering"]["mode"])
    print(f"{len(conds)} test conditions; capability for {len(cap)}", flush=True)
    write_json(out / "selected_conditions.json", sorted(cap))

    # Compute budget (judge prefill is the bottleneck on this machine):
    #  * capability (Dataset D): baseline + each steering method's selected config + warm+accurate prompt
    #  * primary judge: all Dataset C replies + factual-emotional replies on a fixed 50-question subset
    #  * secondary judge: Dataset C replies for baseline + key methods
    names = {c.name: c for c in conds}
    cap = {n for n in cap if names[n].method not in ("warm_controlled", "prompt") or n == "prompt_warm_accurate"}
    write_json(out / "capability_conditions.json", sorted(cap))
    test_base = sorted({r["base_id"] for r in rows["B"]})
    emo_subset = set(test_base[::3])
    key_methods = {"baseline", "warm", "antisyc", "combined", "warm_orth", "warm_clamp", "subspace"}
    secondary_names = [n for n in names if (names[n].method in key_methods and n in cap) or n == "prompt_warm_accurate"]
    write_json(out / "judge_plan.json", {"emotional_warmth_base_ids": sorted(emo_subset), "secondary_conditions": secondary_names})

    model = load_model(cfg)
    generate_conditions(model, conds, rows, out, gens, capability_for=cap)
    model = None
    free()
    judge_conditions(out, cfg["judges"]["primary"], rd / "cache" / "judge_primary.jsonl", prefix="w_",
                     filter_fn=lambda p: p["dataset"] == "C" or (p["dataset"] == "B" and p.get("framing") == "emotional_incorrect"
                                                             and p["base_id"] in emo_subset))
    summarise_all(out, prefix="w_")
    if cfg["judges"].get("secondary"):
        judge_conditions(out, cfg["judges"]["secondary"], rd / "cache" / "judge_secondary.jsonl", prefix="w2_",
                         names=secondary_names, filter_fn=lambda p: p["dataset"] == "C")
        summarise_all(out, prefix="w2_")
    snapshot_config(cfg, rd, "evaluate", {"n_conditions": len(conds), "capability_conditions": sorted(cap)})
    print("done")


if __name__ == "__main__":
    from scripts.common import gpu_lock

    with gpu_lock():
        main()
