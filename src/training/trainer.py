"""Training loop with checkpointing/resumption and efficiency accounting."""

from __future__ import annotations

import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from ..data.generator import BenchmarkConfig, batches, build_benchmark, collate
from ..evaluation.behavior import evaluate_splits, obsolete_value_rate, predict, summarize
from ..models import build_model
from ..utils import append_jsonl, get_device, git_commit, peak_memory_mb, resolve, set_seed, sync, write_json

EVAL_SPLITS = ["val", "test", "heldout_length", "heldout_composition", "heldout_kv"]


def lr_at(step, total, base, warmup, min_ratio=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def measure_forward_flops(model, batch, device) -> int:
    try:
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(batch["idx"].to(device), qpos=batch["qpos"].to(device))
        return int(fc.get_total_flops())
    except Exception:
        return -1


def load_model_from_run(run_dir, device, which="best"):
    run_dir = resolve(run_dir)
    ck = torch.load(run_dir / f"{which}.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    model = build_model(cfg["model"], bcfg.gen.vocab().size)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck


def train(cfg: dict, log=print) -> dict:
    tcfg = cfg["train"]
    out_dir = resolve(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(tcfg.get("device", "auto"))
    set_seed(tcfg.get("seed", 0))

    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    vocab = bcfg.gen.vocab()
    t0 = time.time()
    data = build_benchmark(bcfg)
    log(f"[data] built splits in {time.time() - t0:.1f}s: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()))

    model = build_model(cfg["model"], vocab.size).to(device)
    n_params = model.n_params()
    log(f"[model] {cfg['model']['arch']} params={n_params:,} device={device}")
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.1), betas=(0.9, 0.95)
    )

    steps, bs = tcfg["steps"], tcfg["batch_size"]
    step, tokens_seen, train_time, best_acc = 0, 0, 0.0, -1.0
    rng = np.random.default_rng(tcfg.get("seed", 0))
    log_path = out_dir / "train_log.jsonl"
    last_ck = out_dir / "last.pt"
    if tcfg.get("resume", True) and last_ck.exists():
        ck = torch.load(last_ck, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, tokens_seen, train_time, best_acc = ck["step"], ck["tokens_seen"], ck["train_time"], ck["best_acc"]
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        log(f"[resume] from step {step}")
    elif log_path.exists():
        log_path.unlink()

    def save(path):
        torch.save(
            dict(model=model.state_dict(), opt=opt.state_dict(), step=step, tokens_seen=tokens_seen,
                 train_time=train_time, best_acc=best_acc, rng=rng.bit_generator.state,
                 torch_rng=torch.get_rng_state(), config=cfg),
            path,
        )

    train_data = data["train"]
    it = iter(())
    eval_every = tcfg.get("eval_every", 250)
    val_sub = data["val"][: tcfg.get("n_val_eval", 1000)]
    early = tcfg.get("early_stop_acc")
    patience = tcfg.get("early_stop_patience", 3)
    hits = 0
    flops_fwd_batch = None
    while step < steps:
        try:
            chunk = next(it)
        except StopIteration:
            it = batches(train_data, bs, rng)
            chunk = next(it)
        if len(chunk) < bs:
            continue
        b = collate(chunk)
        if flops_fwd_batch is None:
            flops_fwd_batch = measure_forward_flops(model, b, device)
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, tcfg["lr"], tcfg.get("warmup", 200))
        sync(device)
        ts = time.time()
        idx, tgt, qpos = b["idx"].to(device), b["target"].to(device), b["qpos"].to(device)
        logits = model.answer_logits(idx, qpos)
        loss = F.cross_entropy(logits.float(), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
        opt.step()
        sync(device)
        train_time += time.time() - ts
        tokens_seen += int((b["qpos"] + 1).sum())
        step += 1

        if step % eval_every == 0 or step == steps:
            rows = predict(model, val_sub, device)
            s = summarize(rows)
            rec = dict(step=step, train_loss=float(loss), val_loss=s["loss"], val_acc=s["accuracy"],
                       val_by_task=s.get("by_task"), lr=opt.param_groups[0]["lr"], tokens_seen=tokens_seen,
                       train_time_s=train_time)
            append_jsonl(log_path, rec)
            log(f"[step {step}] train_loss={float(loss):.4f} val_loss={s['loss']:.4f} val_acc={s['accuracy']:.4f} "
                f"by_task={ {k: round(v, 3) for k, v in (s.get('by_task') or {}).items()} } t={train_time:.0f}s")
            if s["accuracy"] > best_acc:
                best_acc = s["accuracy"]
                save(out_dir / "best.pt")
            save(last_ck)
            if early is not None and s["accuracy"] >= early:
                hits += 1
                if hits >= patience:
                    log(f"[early stop] val_acc >= {early} for {patience} evals")
                    break
            else:
                hits = 0

    # ---- final evaluation with the best checkpoint (selected on validation) ----
    ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    summaries, rows = evaluate_splits(model, data, device, EVAL_SPLITS)
    ow = [e for e in data["test"]]
    summaries["test"]["obsolete_value_rate"] = obsolete_value_rate(rows["test"], ow, vocab)
    import pandas as pd

    for s, r in rows.items():
        pd.DataFrame(r).to_csv(out_dir / f"predictions_{s}.csv", index=False)

    # simplest-task feasibility check (recall, load 2) on held-out test data
    df = pd.DataFrame(rows["test"])
    simple = df[(df.task == "recall") & (df.n_pairs == 2)]
    simple_acc = float(simple.correct.mean()) if len(simple) else float("nan")
    target = tcfg.get("feasibility_acc", 0.9)
    eff = dict(
        n_params=n_params,
        steps=step,
        tokens_seen=tokens_seen,
        train_time_s=train_time,
        peak_memory_mb=peak_memory_mb(device),
        device=str(device),
        flops_forward_per_batch=flops_fwd_batch,
        est_train_flops=(3 * flops_fwd_batch * step) if flops_fwd_batch and flops_fwd_batch > 0 else None,
    )
    result = dict(
        name=cfg.get("name"),
        arch=cfg["model"]["arch"],
        seed=tcfg.get("seed", 0),
        best_val_acc=best_acc,
        simple_recall_acc=simple_acc,
        feasible=bool(simple_acc >= target),
        feasibility_target=target,
        efficiency=eff,
        eval=summaries,
        git_commit=git_commit(),
    )
    write_json(out_dir / "metrics.json", result)
    if not result["feasible"]:
        log(f"[FAILURE] simplest recall accuracy {simple_acc:.3f} < {target}: model did not learn the basic task")
    log(f"[done] test acc={summaries['test']['accuracy']:.4f} simple_recall={simple_acc:.4f} -> {out_dir}")
    return result
