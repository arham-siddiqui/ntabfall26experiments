"""Train one architecture.  python -m scripts.train --config configs/bdh.yaml [key=value ...]"""
import argparse

from src.training.trainer import train
from src.utils import load_config, parse_overrides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="training seed (also sets out_dir suffix)")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.steps=500")
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.overrides))
    if a.seed is not None:
        cfg["train"]["seed"] = a.seed
        cfg["out_dir"] = cfg["out_dir"].rsplit("/seed", 1)[0] + f"/seed{a.seed}"
    train(cfg)


if __name__ == "__main__":
    main()
