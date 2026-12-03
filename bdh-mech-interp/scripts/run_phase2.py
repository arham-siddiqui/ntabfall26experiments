"""Phase 2 pipeline: [train] -> audit -> replicate -> signatures -> transfer -> report.

python -m scripts.run_phase2 --config configs/phase2/smoke.yaml
python -m scripts.run_phase2 --config configs/phase2/transfer_pilot.yaml round=dev
python -m scripts.run_phase2 --config configs/phase2/transfer_pilot.yaml round=confirm

Stages are resumable: each writes its outputs under run_dir and is skipped when they exist.
Round "dev" touches only development seeds; round "confirm" additionally loads confirmation
seeds and must only be run after reports/phase2/PROTOCOL.md is frozen (checked via git).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from scripts import run_transfer as rt
from src.data.generator import BenchmarkConfig, build_cf_benchmark, build_phase2_cf, collate
from src.evaluation.causal import run_interventions
from src.evaluation.discovery_cost import CostMeter
from src.interpretability.patching import MultiLayer, families_for
from src.interpretability.signatures import model_signature
from src.interpretability.transfer import Evaluator, all_cells, make_rule
from src.training.trainer import train
from src.utils import ROOT, get_device, git_commit, load_config, parse_overrides, resolve, write_json


def seeds_for(cfg, rnd):
    return list(cfg["dev_seeds"]) + (list(cfg["confirm_seeds"]) if rnd == "confirm" else [])


def protocol_frozen() -> bool:
    p = "reports/phase2/PROTOCOL.md"
    r = subprocess.run(["git", "status", "--porcelain", p], cwd=ROOT, capture_output=True, text=True)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", p], cwd=ROOT, capture_output=True).returncode == 0
    if not tracked or r.stdout.strip():
        return False
    return "Status: FROZEN" in (ROOT / p).read_text()


# ------------------------------------------------------------------ stages
def stage_train(cfg, rnd, log):
    """Only used when cfg['train'] is given (smoke tests / new seeds)."""
    t = cfg.get("train")
    if not t:
        return
    for arch in cfg["archs"]:
        for s in seeds_for(cfg, rnd):
            d = rt.model_dir(cfg, arch, s)
            if (d / "best.pt").exists():
                continue
            mc = load_config(t["configs"][arch])
            mc["data"].update(cfg.get("data_overrides", {}))
            mc["train"].update(t.get("overrides", {}))
            mc["model"].update(t.get("model_overrides", {}).get(arch, {}))
            mc["train"]["seed"] = s
            mc["out_dir"] = str(d)
            log(f"[train] {arch} seed{s} -> {d}")
            train(mc, log=lambda *a: None)


def stage_audit(cfg, rnd, device, log):
    out = resolve(cfg["run_dir"]) / f"audit_{rnd}.json"
    if out.exists():
        return
    rep = dict(git_commit=git_commit(), python=sys.version, torch=torch.__version__, platform=platform.platform(),
               device=str(device), config=cfg, models=[])
    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    for task in cfg["tasks"]:
        d1 = build_phase2_cf(bcfg, task["n_pairs"], 0, cfg.get("split_sizes"))
        d2 = build_phase2_cf(bcfg, task["n_pairs"], 0, cfg.get("split_sizes"))
        h = lambda d: hashlib.sha256(json.dumps({k: [s["prefix_orig"] + s["prefix_cf"] for s in v] for k, v in d.items()}).encode()).hexdigest()
        rep[f"split_hash_{task['name']}"] = h(d1)
        assert h(d1) == h(d2), "phase-2 scenario generation is not deterministic"
    from src.data.generator import build_benchmark
    from src.evaluation.behavior import predict
    test_split = build_benchmark(bcfg)["test"]
    task = cfg["tasks"][0]
    data = build_phase2_cf(bcfg, task["n_pairs"], 0, cfg.get("split_sizes"))["confirm"][:64]
    for arch in cfg["archs"]:
        for s in seeds_for(cfg, rnd):
            mdir = rt.model_dir(cfg, arch, s)
            m, mcfg = rt.load(cfg, arch, s, device)
            m2, _ = rt.load(cfg, arch, s, device)
            met = json.loads((mdir / "metrics.json").read_text())
            ev = Evaluator(m, bcfg.gen, device, CostMeter(device), task["n_pairs"])
            ch = next(ev.chunks(data))
            with torch.no_grad():
                l1, l2 = m(ch.idx, qpos=ch.qpos), m2(ch.idx, qpos=ch.qpos)
            full = make_rule(all_cells(m.n_layer))
            res = ev.evaluate([("sham", full, "orig"), ("whole_cf", full, "cf"), ("ones_cf", "ones", "cf")], data, "evaluation", "audit")
            # whole-memory cf patch must reproduce the cf run's target-query logits
            ev.fam.setup(ch.o1, ch.c1)
            ar = torch.arange(ch.S)
            with torch.no_grad():
                a = torch.ones(ch.S, ev.L * ev.T, device=device)
                with m.patch(ev.fam.patches(a, "cf", ch.info_one)):
                    lp = m(ch.o1["idx"], qpos=ch.o1["qpos"])[ar, ch.o1["qpos"]]
                lc = m(ch.c1["idx"], qpos=ch.c1["qpos"])[ar, ch.c1["qpos"]]
                # future-token leakage: junk tokens after the query must not change patched outputs
                junk = ch.o1["idx"].clone()
                pad = lambda x: torch.cat([x, torch.randint(4, 40, (ch.S, 5), device=device)], 1)
                famj = MultiLayer([f for f in families_for(m, ev.T + 5) if f.name == "kv_pos"])
                famj.setup(dict(ch.o1, idx=pad(junk)), dict(ch.c1, idx=pad(ch.c1["idx"])))
                with m.patch(famj.patches(torch.ones(ch.S, ev.L * (ev.T + 5), device=device), "cf", ch.info_one)):
                    lj = m(pad(junk), qpos=ch.o1["qpos"])[ar, ch.o1["qpos"]]
                famj.pop_norms()
            ev.fam.pop_norms()
            with torch.no_grad():
                recomputed = float(np.mean([r["correct"] for r in predict(m, test_split, device)]))
            entry = dict(arch=arch, seed=s, dir=str(mdir), params=m.n_params(), recomputed_test_acc=recomputed,
                         recorded_test_acc=met["eval"]["test"]["accuracy"], eligible=met["eval"]["test"]["accuracy"] >= cfg["eligibility"]["min_test_acc"],
                         reload_max_abs_diff=float((l1 - l2).abs().max()),
                         sham_max_abs_d_logodds=float(np.abs(res["sham"]["d_logodds"]).max()),
                         whole_cf_vs_ones_max_abs=float(np.abs(res["whole_cf"]["logodds"] - res["ones_cf"]["logodds"]).max()),
                         whole_cf_vs_cf_run_max_abs_logit=float((lp - lc).abs().max()),
                         future_token_max_abs_logit=float((lj - lp).abs().max()),
                         train_commit=met.get("git_commit"), train_seed=met.get("seed"))
            entry["passed"] = bool(abs(recomputed - entry["recorded_test_acc"]) < 0.002 and entry["reload_max_abs_diff"] == 0 and entry["sham_max_abs_d_logodds"] < 1e-3
                                   and entry["whole_cf_vs_cf_run_max_abs_logit"] < 1e-3 and entry["future_token_max_abs_logit"] < 1e-3)
            rep["models"].append(entry)
            log(f"[audit] {arch} seed{s}: passed={entry['passed']} eligible={entry['eligible']} "
                f"(whole-cf vs cf {entry['whole_cf_vs_cf_run_max_abs_logit']:.2e}, future {entry['future_token_max_abs_logit']:.2e})")
    write_json(out, rep)


def stage_replicate(cfg, rnd, device, log):
    """Exact re-run of the Phase-1 token-locality measurement (pilot 4.4a) on every model."""
    od = resolve(cfg["run_dir"]) / "replicate"
    od.mkdir(parents=True, exist_ok=True)
    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    cf = build_cf_benchmark(bcfg)
    icfg = dict(cfg["replicate"])
    for arch in cfg["archs"]:
        for s in seeds_for(cfg, rnd):
            p = od / f"{arch}_seed{s}.csv.gz"
            if p.exists():
                continue
            m, _ = rt.load(cfg, arch, s, device)
            df = run_interventions(m, arch, s, cf, bcfg.gen, device, icfg, log=log)
            df.to_csv(p, index=False)


def stage_signatures(cfg, rnd, device, log):
    od = resolve(cfg["run_dir"]) / "signatures"
    od.mkdir(parents=True, exist_ok=True)
    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    for task in cfg["tasks"]:
        data = build_phase2_cf(bcfg, task["n_pairs"], 0, cfg.get("split_sizes"))["confirm"][: cfg["signatures"]["n_scenarios"]]
        for arch in cfg["archs"]:
            for s in seeds_for(cfg, rnd):
                p = od / f"{task['name']}_{arch}_seed{s}.json"
                if p.exists():
                    continue
                m, _ = rt.load(cfg, arch, s, device)
                sig = model_signature(m, data, bcfg.gen, device, CostMeter(device), task["n_pairs"])
                sig.update(seed=s, task=task["name"])
                write_json(p, sig)
                log(f"[signature] {task['name']} {arch} seed{s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.overrides))
    rnd = cfg.get("round", "dev")
    if rnd == "confirm" and not cfg.get("allow_unfrozen", False) and not protocol_frozen():
        sys.exit("[phase2] refusing to touch confirmation models: reports/phase2/PROTOCOL.md is not committed with 'Status: FROZEN'")
    device = get_device(cfg.get("device", "auto"))
    run_dir = resolve(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / f"config_{rnd}.json", dict(config=cfg, git_commit=git_commit()))
    stages = cfg.get("stages", ["train", "audit", "replicate", "signatures", "transfer", "report"])
    if "train" in stages:
        stage_train(cfg, rnd, print)
    if "audit" in stages:
        stage_audit(cfg, rnd, device, print)
    if "replicate" in stages:
        stage_replicate(cfg, rnd, device, print)
    if "signatures" in stages:
        stage_signatures(cfg, rnd, device, print)
    if "transfer" in stages:
        rt.run(cfg, rnd)
    if "report" in stages:
        subprocess.run([sys.executable, "-m", "scripts.generate_phase2_report", "--run-dir", cfg["run_dir"]], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
