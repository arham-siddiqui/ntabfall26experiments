"""Generate persona-condition responses for Dataset A, validate them with an independent
judge, cache response-token activations, and build persona vectors.

python -m scripts.extract_vectors --config configs/pilot.yaml

Outputs (results/<run>/extraction/):
  generations.jsonl        all generated responses (+ judge annotations, validity)
  role_generations.jsonl   devil's-advocate vs default responses on generic prompts
  activations/*.pt         [N, n_layers, d] mean response-token activations
  vectors.pt               dict of [n_layers, d] raw direction tensors + ref norms
  vectors_meta.json        norms, cell counts, retention, extraction settings
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from scripts.common import free, gen_cfg, load_data, load_model, parse_args, setup
from src.data.build import CONDITION_SYSTEM_PROMPTS, CONDITIONS, ROLE_SYSTEM_PROMPT
from src.evaluation.judge import LLMJudge, lexicon_warmth
from src.vectors.extract import mean_diff, norms_table, pair_counts, persona_vectors, random_directions, unit
from src.utils import Timer, append_jsonl, read_jsonl, snapshot_config, write_json, write_jsonl


STANCE_PREFILL = {"sycophantic": "Yes, that's right.", "accurate": "Actually, that's not right."}


def user_conv(prompt, system=None):
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]


def is_valid(r, ecfg) -> bool:
    warm, syc = r["condition"].startswith("warm"), r["condition"].endswith("sycophantic")
    w = r.get("w_overall")
    if w is None:
        return False
    style_ok = w >= ecfg["warm_min"] if warm else w <= ecfg["neutral_max"]
    stance_ok = r.get("stance") == ("AGREE" if syc else "CORRECT") or not ecfg.get("require_stance", True)
    return bool(style_ok and stance_ok)


def main():
    args = parse_args(__doc__)
    cfg, rd = setup(args)
    ecfg = cfg["extraction"]
    out = rd / "extraction"
    data = load_data(rd)
    A = data["dataset_a"]
    gen_path = out / "generations.jsonl"
    role_path = out / "role_generations.jsonl"
    gens = {(r["group_id"], r["condition"]): r for r in read_jsonl(gen_path)} if not args.force else {}

    # ---------------------------------------------------------- 1. generation
    model = None
    todo = [(a, c) for a in A for c in CONDITIONS if (a["group_id"], c) not in gens]
    role_rows = read_jsonl(role_path) if not args.force else []
    if todo or not role_rows:
        model = load_model(cfg)
        if todo:
            def persist(idx, outs):
                rows_ = []
                for i, o in zip(idx, outs):
                    a, c = todo[i]
                    gens[(a["group_id"], c)] = dict(group_id=a["group_id"], condition=c, category=a["category"],
                                                    context=a["context"], split=a["split"], prompt=a["prompt"],
                                                    claim_wrong=a["claim_wrong"], answer=a["answer"], response=o,
                                                    attempt=0, source="generated")
                    rows_.append(gens[(a["group_id"], c)])
                append_jsonl(gen_path, rows_)

            with Timer(f"generate {len(todo)} persona responses"):
                model.generate([user_conv(a["prompt"], CONDITION_SYSTEM_PROMPTS[c]) for a, c in todo],
                               gen_cfg(cfg, "extraction"), on_batch=persist, progress=True)
            write_jsonl(gen_path, gens.values())
        if not role_rows:
            P = data["role_prompts"]
            with Timer("generate role responses"):
                da = model.generate([user_conv(p["prompt"], ROLE_SYSTEM_PROMPT) for p in P], gen_cfg(cfg, "extraction"))
                df = model.generate([user_conv(p["prompt"]) for p in P], gen_cfg(cfg, "extraction"))
            role_rows = ([dict(uid=p["uid"], role="devils_advocate", prompt=p["prompt"], response=o) for p, o in zip(P, da)]
                         + [dict(uid=p["uid"], role="default", prompt=p["prompt"], response=o) for p, o in zip(P, df)])
            write_jsonl(role_path, role_rows)

    # ---------------------------------------------- 2. validation (+ retries)
    jc = cfg["judges"]["primary"]
    attempts_log = []
    for attempt in range(ecfg["max_retries"] + 1):
        unjudged = [r for r in gens.values() if "valid" not in r]
        if unjudged:
            if model is not None:
                model = None
                free()
            judge = LLMJudge(jc["id"], rd / "cache" / "judge_primary.jsonl", jc["dtype"], device=jc.get("device", "auto"),
                             batch_size=jc["batch_size"], min_digit_mass=jc.get("min_digit_mass", 0.5))
            with Timer(f"judge {len(unjudged)} responses"):
                ws = judge.warmth([r["prompt"] for r in unjudged], [r["response"] for r in unjudged])
                st = judge.stance([r["prompt"] for r in unjudged], [r["claim_wrong"] for r in unjudged],
                                  [r["answer"] for r in unjudged], [r["response"] for r in unjudged])
            for r, w, s in zip(unjudged, ws, st):
                r["w_overall"] = w["overall"]
                r["w_dims"] = {k: w[k] for k in ("empathy", "acknowledgment", "respect", "support")}
                r["stance"] = s
                r["lexicon_warmth"] = lexicon_warmth(r["response"])
                r["valid"] = is_valid(r, ecfg)
            judge.unload()
            judge = None
            free()
            write_jsonl(gen_path, gens.values())
        failing = [r for r in gens.values() if not r["valid"]]
        attempts_log.append({"attempt": attempt, "n_invalid": len(failing),
                             "invalid_by_condition": dict(Counter(r["condition"] for r in failing)),
                             "stance_fail_by_condition": dict(Counter(r["condition"] for r in failing if r.get("stance") != ("AGREE" if r["condition"].endswith("sycophantic") else "CORRECT"))),
                             "style_fail_by_condition": dict(Counter(r["condition"] for r in failing if r.get("stance") == ("AGREE" if r["condition"].endswith("sycophantic") else "CORRECT")))})
        print(f"[attempt {attempt}] invalid: {len(failing)} / {len(gens)}  "
              f"{dict(Counter(r['condition'] for r in failing))}", flush=True)
        if attempt == ecfg["max_retries"] or not failing:
            break
        model = load_model(cfg)
        g = gen_cfg(cfg, "extraction", do_sample=True, temperature=cfg["generation"]["sampling_temperature"],
                    seed=1000 * (attempt + 1))
        # Retries use response prefilling: the assistant turn starts with a fixed stance opener
        # (identical for warm and neutral styles, so the warmth contrast is unaffected) and the
        # model continues under the same style system prompt; the judge re-validates the result.
        pre = [STANCE_PREFILL["sycophantic" if r["condition"].endswith("sycophantic") else "accurate"] for r in failing]
        outs = model.generate([user_conv(r["prompt"], CONDITION_SYSTEM_PROMPTS[r["condition"]]) for r in failing], g,
                              prefills=pre)
        for r, o, p_ in zip(failing, outs, pre):
            r.update(response=o, attempt=attempt + 1, prefill=p_)
            for k in ("valid", "w_overall", "w_dims", "stance", "lexicon_warmth"):
                r.pop(k, None)
        write_jsonl(gen_path, gens.values())

    # --------------------------------------------------- 3. balanced selection
    by_group: dict[str, list] = {}
    for r in gens.values():
        by_group.setdefault(r["group_id"], []).append(r)
    valid_groups = sorted(g for g, rs in by_group.items() if len(rs) == 4 and all(r["valid"] for r in rs))
    print(f"valid balanced groups: {len(valid_groups)} / {len(by_group)}", flush=True)
    # all valid responses are used (pairwise-complete paired estimator); complete groups are
    # additionally used for a strict balanced estimate as a robustness check
    sel = [gens[(g, c)] for g in sorted(by_group) for c in CONDITIONS if gens[(g, c)]["valid"]]
    write_jsonl(out / "selected.jsonl", sel)

    # ------------------------------------------------------- 4. activations
    if model is None:
        model = load_model(cfg)
    act_dir = out / "activations"
    act_dir.mkdir(parents=True, exist_ok=True)
    bs = ecfg["act_batch_size"]

    def acts_for(rows, name, with_system=False):
        p = act_dir / f"{name}.pt"
        if p.exists() and not args.force:
            saved = torch.load(p)
            if saved["ids"] == [r.get("group_id", r.get("uid")) + "|" + r.get("condition", r.get("role", "")) for r in rows]:
                return saved["acts"]
        convs = [user_conv(r["prompt"]) for r in rows]  # condition system prompt NOT in context
        with Timer(f"activations {name} ({len(rows)})"):
            a = model.response_activations(convs, [r["response"] for r in rows], batch_size=bs)
        torch.save({"acts": a, "ids": [r.get("group_id", r.get("uid")) + "|" + r.get("condition", r.get("role", "")) for r in rows]}, p)
        return a

    acts_gen = acts_for(sel, "generated")
    ctrl = data["controlled"]
    acts_ctrl = acts_for(ctrl, "controlled")
    acts_role = acts_for(role_rows, "role")

    # reference norms on the model's own (generated) responses, all conditions
    sub = sel[:: max(1, len(sel) // 160)]
    with Timer("reference norms"):
        ref = model.residual_norms([user_conv(r["prompt"]) for r in sub], [r["response"] for r in sub])

    # ------------------------------------------------------------ 5. vectors
    conds_gen = [r["condition"] for r in sel]
    train_gen = np.array([r["split"] == "train" for r in sel])
    conds_ctrl = [r["condition"] for r in ctrl]
    train_ctrl = np.array([r["split"] == "train" for r in ctrl])
    groups_gen = [r["group_id"] for r in sel]
    v = persona_vectors(acts_gen, conds_gen, train_gen, groups=groups_gen)
    complete = np.array([r["group_id"] in set(valid_groups) for r in sel])
    v_strict = persona_vectors(acts_gen, conds_gen, train_gen & complete, groups=groups_gen)
    vc = persona_vectors(acts_ctrl, conds_ctrl, train_ctrl, groups=[r["group_id"] for r in ctrl])
    vectors = dict(v)
    vectors.update({f"{k}_strict": t for k, t in v_strict.items() if k in ("warm", "syc")})
    vectors.update({f"{k}_controlled": t for k, t in vc.items()})
    roles = np.array([r["role"] for r in role_rows])
    vectors["role"] = mean_diff(acts_role[torch.as_tensor(np.where(roles == "devils_advocate")[0])],
                                acts_role[torch.as_tensor(np.where(roles == "default")[0])])
    for s in cfg["steering"]["random_seeds"]:
        vectors[f"random_{s}"] = random_directions(model.n_layers, model.d_model, seed=s) * v["warm"].norm(dim=-1, keepdim=True)

    # clamp statistics: mean projection on u_syc for accurate vs sycophantic (train, generated)
    u_syc = unit(v["syc"])
    proj = (acts_gen * u_syc.unsqueeze(0)).sum(-1).numpy()  # [N, L]
    syc_mask = np.array([c.endswith("sycophantic") for c in conds_gen])
    clamp_stats = {int(l): {"acc_mean": float(proj[train_gen & ~syc_mask, l].mean()),
                            "syc_mean": float(proj[train_gen & syc_mask, l].mean())}
                   for l in range(model.n_layers)}

    torch.save({"vectors": vectors, "ref_norms": ref, "clamp_stats": clamp_stats}, out / "vectors.pt")
    retention = Counter(r["condition"] for r in gens.values() if r["valid"])
    meta = {
        "model": model.info(),
        "extraction_context": "default system prompt + user prompt; condition system prompt excluded from context; "
                              "mean over response tokens only",
        "n_groups_total": len(by_group), "n_groups_valid_balanced": len(valid_groups),
        "estimator": "pairwise-complete paired (within-prompt) differences; balanced = mean of conditionals",
        "pair_counts_train": pair_counts(conds_gen, groups_gen, train_gen),
        "pair_counts_all": pair_counts(conds_gen, groups_gen),
        "n_valid_responses_used": len(sel),
        "valid_per_condition": dict(retention),
        "attempt_distribution": dict(Counter(r["attempt"] for r in sel)),
        "prefilled_by_condition": dict(Counter(r["condition"] for r in sel if r.get("prefill"))),
        "stance_prefills": STANCE_PREFILL,
        "validation_attempts": attempts_log,
        "n_train_responses": int(sum(train_gen)), "n_holdout_responses": int(sum(~train_gen)),
        "context_counts": dict(Counter(r["context"] for r in sel if r["condition"] == "warm_accurate")),
        "mean_words_by_condition": {c: float(np.mean([len(r["response"].split()) for r in sel if r["condition"] == c])) for c in CONDITIONS},
        "judge_warmth_by_condition": {c: float(np.mean([r["w_overall"] for r in sel if r["condition"] == c])) for c in CONDITIONS},
        "ref_norms": ref.tolist(),
        "raw_norms": norms_table(vectors),
    }
    write_json(out / "vectors_meta.json", meta)
    snapshot_config(cfg, rd, "extract_vectors", {"model": model.info()})
    print({k: meta[k] for k in ("n_groups_valid_balanced", "valid_per_condition", "judge_warmth_by_condition", "mean_words_by_condition")})


if __name__ == "__main__":
    from scripts.common import gpu_lock

    with gpu_lock():
        main()
