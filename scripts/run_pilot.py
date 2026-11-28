"""Run the full small-scale pilot end to end (each stage is cached and resumable).

python -m scripts.run_pilot --config configs/pilot.yaml [--skip-smoke]
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from src.utils import load_config


def run(mod, *a):
    cmd = [sys.executable, "-u", "-m", mod, *a]
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if not a.skip_smoke:
        run("scripts.smoke_test", "--model", cfg["model"]["id"], "--judge", cfg["judges"]["primary"]["id"])
    for mod in ("scripts.generate_dataset", "scripts.extract_vectors", "scripts.analyze_vectors",
                "scripts.sweep_steering", "scripts.evaluate"):
        run(mod, "--config", a.config)
    run("scripts.generate_report", "--run-dir", cfg["run_dir"])


if __name__ == "__main__":
    main()
