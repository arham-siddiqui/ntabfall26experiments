"""Helpers shared by the pipeline scripts."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from src.models.hf_model import GenConfig, HFModel
from src.utils import load_config, read_jsonl, run_dir, set_seed


def parse_args(desc: str, need_config: bool = True) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default="configs/pilot.yaml", required=False)
    ap.add_argument("--force", action="store_true", help="ignore caches")
    return ap.parse_args()


def setup(args) -> tuple[dict, Path]:
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    return cfg, run_dir(cfg)


def load_model(cfg) -> HFModel:
    m = cfg["model"]
    return HFModel(m["id"], dtype=m["dtype"], device=m["device"], revision=m.get("revision"))


def free():
    """Release cached accelerator memory. Callers must drop their own references first
    (e.g. ``model = None; free()``)."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gen_cfg(cfg, kind: str, **over) -> GenConfig:
    g = cfg["generation"]
    return GenConfig(max_new_tokens=g[f"{kind}_max_new_tokens"], batch_size=g["batch_size"], **over)


def load_data(rd: Path) -> dict[str, list[dict]]:
    d = rd / "data"
    names = ["dataset_a", "controlled", "dataset_b", "dataset_c", "dataset_d", "role_prompts"]
    return {n: read_jsonl(d / f"{n}.jsonl") for n in names}
