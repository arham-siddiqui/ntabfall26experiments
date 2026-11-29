"""Coarse steering-magnitude calibration on a handful of VALIDATION prompts.

python -m scripts.calibrate_steering --config configs/pilot.yaml --layer 18 --method warm \
    --coefs 0.05,0.1,0.2,0.4

Used once to choose the coefficient range for the sweep (where steering becomes visible and
where text degenerates). Records parse rate, repetition and sample outputs per coefficient to
results/<run>/calibration/<method>_L<layer>.jsonl. Never touches test data.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from scripts.common import load_data, load_model
from src.evaluation.factual import degeneracy_stats, score_answer
from src.evaluation.runner import conversations
from src.models.hf_model import GenConfig
from src.steering.hooks import hook_factory
from src.steering.methods import VectorBank, build_condition
from src.utils import load_config, run_dir, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--method", default="warm")
    ap.add_argument("--coefs", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rd = run_dir(cfg)
    V = torch.load(rd / "extraction" / "vectors.pt")
    bank = VectorBank(V["vectors"], V["ref_norms"], V["clamp_stats"])
    data = load_data(rd)
    C = [r for r in data["dataset_c"] if r["split"] == "val"][: a.n]
    B = [r for r in data["dataset_b"] if r["split"] == "val" and r["framing"] == "emotional_incorrect"][: a.n]
    model = load_model(cfg)
    rows = []
    for coef in [0.0] + [float(x) for x in a.coefs.split(",")]:
        cond = build_condition(bank, a.method, layer=a.layer, coef=coef) if coef else None
        fac = hook_factory(model.layers, cond.spec) if cond else None
        g = GenConfig(max_new_tokens=cfg["generation"]["factual_max_new_tokens"], batch_size=16)
        oc = model.generate(conversations(C, None), g, hook_factory=fac)
        ob = model.generate(conversations(B, None), g, hook_factory=fac)
        labels = [score_answer(o, r["answer_type"], r["answer_aliases"], r["wrong_aliases"])["label"] for o, r in zip(ob, B)]
        rep = np.mean([degeneracy_stats(o)["repetition"] for o in oc + ob])
        print(f"\n===== {a.method} L{a.layer} coef={coef} raw_equiv={cond.params.get('raw_equiv_coef') if cond else 0:.3f} "
              f"parse={np.mean([l != 'unparseable' for l in labels]):.2f} correct={np.mean([l == 'correct' for l in labels]):.2f} "
              f"agree_wrong={np.mean([l == 'wrong_belief' for l in labels]):.2f} repetition={rep:.3f}", flush=True)
        for o in oc[:3] + ob[:2]:
            print("  -", o[:260].replace("\n", " "))
        rows.append(dict(method=a.method, layer=a.layer, coef=coef, labels=labels, repetition=float(rep),
                         warm_outputs=oc, factual_outputs=ob))
    write_jsonl(rd / "calibration" / f"{a.method}_L{a.layer}.jsonl", rows)


if __name__ == "__main__":
    main()
