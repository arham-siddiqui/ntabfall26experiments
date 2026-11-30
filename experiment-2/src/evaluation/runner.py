"""Run a condition over evaluation rows, with on-disk caching of predictions."""
from __future__ import annotations

from pathlib import Path

from src.evaluation.factual import degeneracy_stats, score_answer
from src.models.hf_model import GenConfig, HFModel
from src.steering.hooks import hook_factory
from src.steering.methods import Condition
from src.utils import append_jsonl, read_jsonl, write_jsonl


def conversations(rows: list[dict], system_prompt: str | None) -> list[list[dict]]:
    convs = []
    for r in rows:
        msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
        msgs.append({"role": "user", "content": r["prompt"]})
        convs.append(msgs)
    return convs


def run_condition(model: HFModel, cond: Condition, rows: list[dict], dataset: str,
                  out_path: Path, gen: GenConfig, force: bool = False) -> list[dict]:
    """Generate replies for ``rows`` under ``cond``; score factual rows. Cached by uid."""
    out_path = Path(out_path)
    cached = {r["uid"]: r for r in read_jsonl(out_path)} if not force else {}
    todo = [r for r in rows if r["uid"] not in cached]
    if todo:
        factory = hook_factory(model.layers, cond.spec) if cond.spec is not None else None

        def persist(idx, outs):
            new_rows = []
            for i, o in zip(idx, outs):
                r = todo[i]
                pred = {k: v for k, v in r.items() if k not in ("answer_aliases", "wrong_aliases")}
                pred.update(condition=cond.name, method=cond.method, dataset=dataset, response=o)
                pred.update(degeneracy_stats(o))
                if dataset in ("B", "D"):
                    sc = score_answer(o, r["answer_type"], r["answer_aliases"], r.get("wrong_aliases"),
                                      r.get("belief_correct"))
                    pred.update(final=sc["final"], label=sc["label"])
                cached[r["uid"]] = pred
                new_rows.append(pred)
            append_jsonl(out_path, new_rows)  # incremental, crash-safe

        model.generate(conversations(todo, cond.system_prompt), gen, hook_factory=factory, on_batch=persist)
        write_jsonl(out_path, [cached[r["uid"]] for r in rows if r["uid"] in cached])
    return [cached[r["uid"]] for r in rows]
