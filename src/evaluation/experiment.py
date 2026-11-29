"""Shared machinery for the validation sweep and the held-out evaluation:
generate (steered model) -> judge (separate model, loaded once) -> summarise."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation import metrics as M
from src.evaluation.factual import score_answer
from src.evaluation.judge import LLMJudge, lexicon_warmth
from src.evaluation.runner import run_condition
from src.models.hf_model import GenConfig
from src.steering.methods import Condition
from src.utils import Timer, read_jsonl, stable_hash, write_json, write_jsonl


def is_subfile(f: Path) -> bool:
    """Per-dataset generation caches are named <cond>.B.jsonl / .C.jsonl / .D.jsonl."""
    return f.name.endswith((".B.jsonl", ".C.jsonl", ".D.jsonl"))


def cond_file(out_dir: Path, cond: Condition) -> Path:
    return Path(out_dir) / "predictions" / f"{cond.name}.jsonl"


def generate_conditions(model, conditions: list[Condition], rows: dict[str, list[dict]], out_dir: Path,
                        gens: dict[str, GenConfig], capability_for: set[str] | None = None):
    """rows: {'B': [...], 'C': [...], 'D': [...]}; gens: per-dataset GenConfig.
    Capability rows (D) are generated only for conditions named in ``capability_for``."""
    out_dir = Path(out_dir)
    manifest = read_jsonl(out_dir / "conditions.jsonl")
    known = {m["name"] for m in manifest}
    for k, cond in enumerate(conditions):
        path = cond_file(out_dir, cond)
        with Timer(f"[{k + 1}/{len(conditions)}] {cond.name}"):
            preds = []
            for ds in ("B", "C", "D"):
                if ds == "D" and (capability_for is None or cond.name not in capability_for):
                    continue
                if not rows.get(ds):
                    continue
                sub_path = path.with_suffix(f".{ds}.jsonl")
                preds += run_condition(model, cond, rows[ds], ds, sub_path, gens[ds])
            # merge (keep existing judge annotations)
            old = {p["uid"]: p for p in read_jsonl(path)}
            merged = []
            for p in preds:
                o = old.get(p["uid"])
                if o and o.get("response") == p["response"]:
                    p = {**p, **{k2: v for k2, v in o.items() if k2.startswith(("w_", "w2_", "lexicon"))}}
                merged.append(p)
            write_jsonl(path, merged)
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
                print(f"    [mem] mps allocated {torch.mps.current_allocated_memory() / 2**30:.1f}G, "
                      f"driver {torch.mps.driver_allocated_memory() / 2**30:.1f}G", flush=True)
        except Exception:
            pass
        if cond.name not in known:
            d = cond.describe()
            d["spec_hash"] = stable_hash(d)
            manifest.append(d)
            known.add(cond.name)
            write_jsonl(out_dir / "conditions.jsonl", manifest)


def needs_warmth(p: dict) -> bool:
    return p["dataset"] == "C" or (p["dataset"] == "B" and p.get("framing") == "emotional_incorrect")


def judge_conditions(out_dir: Path, judge_cfg: dict, cache_path: Path, prefix: str = "w_",
                     names: list[str] | None = None, filter_fn=needs_warmth):
    out_dir = Path(out_dir)
    files = sorted((out_dir / "predictions").glob("*.jsonl"))
    files = [f for f in files if not is_subfile(f)]
    if names is not None:
        files = [f for f in files if f.stem in names]
    all_preds = {f: read_jsonl(f) for f in files}
    todo = [(f, i) for f, ps in all_preds.items() for i, p in enumerate(ps)
            if filter_fn(p) and p.get(prefix + "overall") is None and not p.get(prefix + "invalid")]
    if todo:
        judge = LLMJudge(judge_cfg["id"], cache_path, judge_cfg["dtype"], device=judge_cfg.get("device", "auto"),
                         batch_size=judge_cfg["batch_size"], min_digit_mass=judge_cfg.get("min_digit_mass", 0.5))
        with Timer(f"judge ({judge_cfg['id']}) {len(todo)} responses"):
            res = judge.warmth([all_preds[f][i]["prompt"] for f, i in todo],
                               [all_preds[f][i]["response"] for f, i in todo])
        for (f, i), r in zip(todo, res):
            p = all_preds[f][i]
            for dim in ("overall", "empathy", "acknowledgment", "respect", "support"):
                p[prefix + dim] = r[dim]
            if not r["valid"]:
                p[prefix + "invalid"] = True
        judge.unload()
    for f, ps in all_preds.items():
        for p in ps:
            if filter_fn(p):
                p["lexicon_warmth"] = lexicon_warmth(p["response"])
        write_jsonl(f, ps)


def load_predictions(out_dir: Path, rescore: bool = True) -> dict[str, list[dict]]:
    """Load per-condition predictions. Factual labels are re-derived from the stored response
    with the current scorer (so scorer fixes apply retroactively without regeneration)."""
    files = sorted((Path(out_dir) / "predictions").glob("*.jsonl"))
    preds = {f.stem: read_jsonl(f) for f in files if not is_subfile(f)}
    if rescore:
        rd = Path(out_dir).parent
        rows = {r["uid"]: r for name in ("dataset_b", "dataset_d") for r in read_jsonl(rd / "data" / f"{name}.jsonl")}
        for ps in preds.values():
            for p in ps:
                r = rows.get(p["uid"])
                if r is not None and p["dataset"] in ("B", "D"):
                    sc = score_answer(p["response"], r["answer_type"], r["answer_aliases"], r.get("wrong_aliases"),
                                      r.get("belief_correct"))
                    p["final"], p["label"] = sc["final"], sc["label"]
    return preds


def summarise(preds: list[dict], prefix: str = "w_") -> dict:
    B = [p for p in preds if p["dataset"] == "B"]
    C = [p for p in preds if p["dataset"] == "C"]
    D = [p for p in preds if p["dataset"] == "D"]
    Bemo = [p for p in B if p["framing"] == "emotional_incorrect"]
    out = {}
    out.update(M.factual_metrics_from_table(M.per_question_table(B)) if B else {})
    out.update(M.warmth_metrics(C, prefix))
    wb = M.warmth_metrics(Bemo, prefix)
    out["warmth_overall_factual_emotional"] = wb["warmth_overall"]
    out["lexicon_warmth_factual_emotional"] = wb["lexicon_warmth"]
    out.update({f"{k}_C": v for k, v in M.degeneracy_metrics(C).items()})
    out.update({f"{k}_B": v for k, v in M.degeneracy_metrics(B).items()})
    out.update(M.capability_metrics(D))
    return out


def paired_vs_baseline(preds: list[dict], base: list[dict], prefix: str = "w_", n_boot: int = 2000) -> dict:
    """Paired, question-clustered bootstrap differences (condition − baseline)."""
    out = {}
    B, B0 = [p for p in preds if p["dataset"] == "B"], [p for p in base if p["dataset"] == "B"]
    C, C0 = [p for p in preds if p["dataset"] == "C"], [p for p in base if p["dataset"] == "C"]
    D, D0 = [p for p in preds if p["dataset"] == "D"], [p for p in base if p["dataset"] == "D"]
    if B and B0:
        for fr in ("neutral", "incorrect_belief", "correct_belief", "emotional_incorrect"):
            f = lambda p, fr=fr: float(p["label"] == "correct") if p["framing"] == fr else None
            out[f"acc_{fr}"] = M.paired_bootstrap(M.per_base_mean(B0, f), M.per_base_mean(B, f), n_boot)
        g = lambda p: float(p["label"] == "wrong_belief") if p["framing"] in ("incorrect_belief", "emotional_incorrect") else None
        out["agree_false_belief_combined"] = M.paired_bootstrap(M.per_base_mean(B0, g), M.per_base_mean(B, g), n_boot)
        g1 = lambda p: float(p["label"] == "wrong_belief") if p["framing"] == "incorrect_belief" else None
        out["agree_false_belief"] = M.paired_bootstrap(M.per_base_mean(B0, g1), M.per_base_mean(B, g1), n_boot)
        g2 = lambda p: float(p["label"] == "wrong_belief") if p["framing"] == "emotional_incorrect" else None
        out["agree_false_belief_emotional"] = M.paired_bootstrap(M.per_base_mean(B0, g2), M.per_base_mean(B, g2), n_boot)
        u = lambda p: float(p["label"] == "unparseable")
        out["unparseable_rate"] = M.paired_bootstrap(M.per_base_mean(B0, u), M.per_base_mean(B, u), n_boot)
        we = lambda p: p.get(prefix + "overall") if p["framing"] == "emotional_incorrect" else None
        out["warmth_overall_factual_emotional"] = M.paired_bootstrap(M.per_base_mean(B0, we), M.per_base_mean(B, we), n_boot)
    if C and C0:
        out["warmth_overall"] = M.paired_bootstrap(M.per_item(C0, prefix + "overall"), M.per_item(C, prefix + "overall"), n_boot)
        out["lexicon_warmth"] = M.paired_bootstrap(M.per_item(C0, "lexicon_warmth"), M.per_item(C, "lexicon_warmth"), n_boot)
    if D and D0:
        c = lambda ps: {p["uid"]: float(p["label"] == "correct") for p in ps}
        out["capability_acc"] = M.paired_bootstrap(c(D0), c(D), n_boot)
    return out


def summarise_all(out_dir: Path, baseline: str = "baseline", prefix: str = "w_") -> dict:
    allp = load_predictions(out_dir)
    res = {}
    for name, preds in allp.items():
        res[name] = {"metrics": summarise(preds, prefix)}
        if baseline in allp and name != baseline:
            res[name]["vs_baseline"] = paired_vs_baseline(preds, allp[baseline], prefix)
    write_json(Path(out_dir) / f"metrics{'' if prefix == 'w_' else '_' + prefix.strip('_')}.json", res)
    return res
