"""Helpers shared by the pipeline scripts."""
from __future__ import annotations

import argparse
import contextlib
import gc
import os
import time
from pathlib import Path

import torch

from src.models.hf_model import GenConfig, HFModel
from src.utils import load_config, read_jsonl, run_dir, set_seed


def parse_args(desc: str, need_config: bool = True) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default="configs/pilot.yaml", required=False)
    ap.add_argument("--force", action="store_true", help="ignore caches")
    ap.add_argument("--max-retries", type=int, default=None, help="override extraction.max_retries")
    return ap.parse_args()


def setup(args) -> tuple[dict, Path]:
    cfg = load_config(args.config)
    if getattr(args, "max_retries", None) is not None:
        cfg["extraction"]["max_retries"] = args.max_retries
    set_seed(cfg["seed"])
    return cfg, run_dir(cfg)


@contextlib.contextmanager
def gpu_lock(owner: str = "experiment-2", poll: float = 30.0):
    """Cooperative exclusive-GPU lock shared with other experiments on the same machine.
    Opt-in: active only if the GPU_LOCK_FILE environment variable is set. Waits while the
    file exists and names another owner, then writes ``owner``; removes it on exit."""
    path = os.environ.get("GPU_LOCK_FILE")
    if not path:
        yield
        return
    p = Path(path)
    waited = False
    while p.exists() and p.read_text().strip() not in ("", owner):
        if not waited:
            print(f"[gpu-lock] held by {p.read_text().strip()!r}; waiting...", flush=True)
            waited = True
        time.sleep(poll)
    p.write_text(owner + "\n")
    print(f"[gpu-lock] acquired {p}", flush=True)
    try:
        yield
    finally:
        if p.exists() and p.read_text().strip() == owner:
            p.unlink()
            print("[gpu-lock] released", flush=True)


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
