"""Run the complete small-scale pilot: train all architectures/seeds, analyse, intervene, report.

python -m scripts.run_pilot --config configs/pilot.yaml        # full pilot (GPU/MPS recommended)
python -m scripts.run_pilot --config configs/smoke.yaml        # tiny CPU end-to-end check

Training runs with an existing metrics.json are skipped (checkpoints also allow resumption).
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.training.trainer import train
from src.utils import deep_merge, load_config, parse_overrides, resolve


def run_cfgs(cfg):
    for arch in cfg["archs"]:
        for seed in cfg["seeds"]:
            m = load_config(cfg["models"][arch])
            m = deep_merge(m, {"data": cfg["data"], "train": cfg.get("train_overrides", {}),
                               "model": (cfg.get("model_overrides") or {}).get(arch, {})})
            m["train"]["seed"] = seed
            m["out_dir"] = f"{cfg['run_dir']}/{arch}/seed{seed}"
            yield arch, seed, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.overrides))
    if not a.skip_train:
        for arch, seed, m in run_cfgs(cfg):
            if (resolve(m["out_dir"]) / "metrics.json").exists():
                print(f"[pilot] {arch} seed{seed}: already trained, skipping")
                continue
            print(f"[pilot] training {arch} seed{seed}")
            train(m)
    py = sys.executable
    ov = a.overrides
    subprocess.run([py, "-m", "scripts.analyze_activations", "--config", a.config, *ov], check=True)
    subprocess.run([py, "-m", "scripts.run_interventions", "--config", a.config, *ov], check=True)
    rep = ["--report-dir", a.report_dir] if a.report_dir else []
    subprocess.run([py, "-m", "scripts.generate_report", "--run-dir", cfg["run_dir"], *rep], check=True)


if __name__ == "__main__":
    main()
