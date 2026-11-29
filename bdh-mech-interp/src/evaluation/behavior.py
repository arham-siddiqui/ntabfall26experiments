"""Behavioural evaluation: exact-match accuracy at the query position with breakdowns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..data.generator import batches, collate


@torch.no_grad()
def predict(model, examples, device, batch_size=256, value_range=None):
    """Returns per-example dicts with prediction, correctness, loss, target log-prob."""
    model.eval()
    rows = []
    for chunk in batches(examples, batch_size):
        b = collate(chunk)
        idx, tgt, qpos = b["idx"].to(device), b["target"].to(device), b["qpos"].to(device)
        logits = model.answer_logits(idx, qpos).float()
        if value_range is not None:  # restrict argmax to value tokens (reported separately)
            lo, hi = value_range
            pred_v = logits[:, lo:hi].argmax(-1) + lo
        else:
            pred_v = None
        loss = F.cross_entropy(logits, tgt, reduction="none")
        pred = logits.argmax(-1)
        for i, e in enumerate(chunk):
            rows.append(
                dict(
                    pred=int(pred[i]),
                    correct=bool(pred[i] == tgt[i]),
                    correct_values_only=bool(pred_v[i] == tgt[i]) if pred_v is not None else None,
                    loss=float(loss[i]),
                    **{k: e[k] for k in e if k not in ("tokens",)},
                )
            )
    return rows


def distance_bucket(d: int) -> str:
    for lo, hi in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64)):
        if lo <= d < hi:
            return f"{lo}-{hi - 1}"
    return "64+"


def summarize(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = dict(n=len(df), accuracy=float(df.correct.mean()), loss=float(df.loss.mean()))
    if "task" in df:
        out["by_task"] = df.groupby("task").correct.mean().to_dict()
        out["by_load"] = {int(k): v for k, v in df.groupby("n_pairs").correct.mean().items()}
        out["by_task_load"] = {
            f"{t}|{int(n)}": v for (t, n), v in df.groupby(["task", "n_pairs"]).correct.mean().items()
        }
        df["dist_bucket"] = df.distance.map(distance_bucket)
        out["by_distance"] = df.groupby("dist_bucket").correct.mean().to_dict()
        out["by_distractors"] = {int(k): v for k, v in df.groupby("n_distractors").correct.mean().items()}
        ow = df[df.query_overwritten]
        out["overwrite_accuracy"] = float(ow.correct.mean()) if len(ow) else None
        if len(ow):
            # how often the model returns the obsolete value is computed in evaluate_overwrite_errors
            pass
    return out


def evaluate_splits(model, data: dict, device, splits, batch_size=256) -> tuple[dict, dict]:
    summaries, all_rows = {}, {}
    for s in splits:
        if s not in data:
            continue
        rows = predict(model, data[s], device, batch_size)
        all_rows[s] = rows
        summaries[s] = summarize(rows)
    return summaries, all_rows


def obsolete_value_rate(rows: list[dict], examples: list[dict], vocab) -> float | None:
    """Among overwritten-key queries, fraction of predictions equal to an earlier (obsolete) value."""
    n = hit = 0
    for r, e in zip(rows, examples):
        if not e.get("query_overwritten"):
            continue
        toks = e["tokens"]
        qk = toks[-1]
        vals = [toks[i + 2] for i in range(len(toks) - 2) if toks[i] == vocab.WRITE and toks[i + 1] == qk]
        n += 1
        hit += int(r["pred"] in vals[:-1] and r["pred"] != vals[-1])
    return hit / n if n else None
