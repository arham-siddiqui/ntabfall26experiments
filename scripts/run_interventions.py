"""Phase 4 causal memory interventions for every trained run in the pilot config.

python -m scripts.run_interventions --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from src.data.generator import BenchmarkConfig, build_cf_benchmark
from src.evaluation.causal import ScenarioChunk, aligned_alpha, answer_logits, run_interventions
from src.interpretability.patching import MultiLayer, families_for
from src.training.trainer import load_model_from_run
from src.utils import get_device, load_config, parse_overrides, resolve, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--archs", nargs="*", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.overrides))
    icfg = dict(cfg.get("interventions", {}))
    device = get_device(icfg.get("device", "auto"))
    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    cf = build_cf_benchmark(bcfg)
    run_dir = resolve(cfg["run_dir"])
    out = run_dir / "interventions"
    out.mkdir(parents=True, exist_ok=True)
    examples = []
    for arch in a.archs or cfg["archs"]:
        for seed in cfg["seeds"]:
            rd = run_dir / arch / f"seed{seed}"
            if not (rd / "best.pt").exists():
                print(f"[interv] skip {rd} (no checkpoint)")
                continue
            if (out / f"{arch}_seed{seed}{icfg.get('tag', '')}.csv.gz").exists() and not icfg.get("overwrite", False):
                print(f"[interv] {arch} seed{seed}{icfg.get('tag', '')}: results exist, skipping")
                continue
            model, mcfg, _ = load_model_from_run(rd, device)
            for p in model.parameters():
                p.requires_grad_(False)
            if seed == cfg["seeds"][0] and not icfg.get("tag"):
                examples += example_predictions(model, arch, cf, bcfg.gen, device)
            df = run_interventions(model, arch, seed, cf, bcfg.gen, device, icfg)
            df.to_csv(out / f"{arch}_seed{seed}{icfg.get('tag', '')}.csv.gz", index=False)
            print(f"[interv] wrote {len(df)} rows for {arch} seed{seed}")
        if examples:
            write_json(out / "examples.json", examples)
    write_json(out / "interventions_meta.json", dict(config=cfg))


@torch.no_grad()
def example_predictions(model, arch, cf, gen, device, n=4):
    """Decoded predictions for a few test scenarios: original, counterfactual, and token-aligned
    KV patch of the changed write at all layers (common family)."""
    V = gen.vocab()
    ch = ScenarioChunk(cf["cf_test"][:n], gen, device)
    T = ch.idx.shape[1]
    fam = MultiLayer([f for f in families_for(model, T) if f.name == "kv_pos"])
    fam.setup(ch.o1, ch.c1)
    a = aligned_alpha(fam, ch, with_key=True)
    po = answer_logits(model, ch.idx, ch.qpos).argmax(-1)
    cf_idx = ch.idx.clone()
    for i, sc in enumerate(ch.sc):
        rows = (ch.sc_idx == i).nonzero().squeeze(1)
        cf_idx[rows, : len(sc["prefix_cf"])] = torch.tensor(sc["prefix_cf"], device=device)
    pc = answer_logits(model, cf_idx, ch.qpos).argmax(-1)
    with model.patch(fam.patches(a.index_select(0, ch.sc_idx), "cf", ch.info_all)):
        pp = answer_logits(model, ch.idx, ch.qpos).argmax(-1)
    out = []
    for i, sc in enumerate(ch.sc):
        rows = (ch.sc_idx == i).nonzero().squeeze(1).tolist()
        out.append(dict(arch=arch, prefix=V.decode(sc["prefix_orig"]), changed_key=f"K{sc['keys'][sc['changed']]}",
                        orig_value=f"v{sc['values_orig'][sc['changed']]}", cf_value=f"v{sc['values_cf'][sc['changed']]}",
                        patch="token-aligned KV patch of the changed write (key+value tokens), all layers",
                        queries=[dict(key=V.decode([ch.idx[r, ch.qpos[r]].item()]), pred_orig=V.decode([po[r].item()]),
                                      pred_cf=V.decode([pc[r].item()]), pred_patched=V.decode([pp[r].item()])) for r in rows]))
    return out


if __name__ == "__main__":
    main()
