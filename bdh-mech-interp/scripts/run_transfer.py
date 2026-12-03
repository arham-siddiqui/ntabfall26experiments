"""Phase 2 transfer stage: discover token-role rules on source models, transfer them to target
models under regimes A (zero-shot), C/I (source-initialised few-shot), J (target-only few-shot,
same budget), D (full target discovery), E (architecture-only heuristics) and controls.

python -m scripts.run_transfer --config configs/phase2/transfer_pilot.yaml [round=dev|confirm]

Outputs (run_dir/transfer/<task>/):
  discovery/<arch>_seed<s>.json   greedy rule on the model's disc split + trace + bootstrap rules + cost
  atp_validation/<arch>_seed<s>.json   AtP cell scores vs exact single-cell effects (disc split)
  results_<round>.csv.gz          per-scenario metrics for every (target, condition) evaluation
  costs_<round>.csv               target-adaptation cost per (target, method, source, budget, rep)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from src.data.generator import BenchmarkConfig, build_phase2_cf
from src.evaluation.discovery_cost import CostMeter, flops_per_token
from src.interpretability.transfer import (
    Evaluator, all_cells, atp_prefix_discover, control_rules, greedy_discover, heuristic_rules,
    make_rule, present_cells, source_init_calibrate,
)
from src.training.trainer import load_model_from_run
from src.utils import get_device, load_config, parse_overrides, resolve, write_json


def model_dir(cfg, arch, seed):
    root = cfg["models_root"]["dev"] if seed in cfg["dev_seeds"] else cfg["models_root"]["confirm"]
    return resolve(f"{root}/{arch}/seed{seed}")


def load(cfg, arch, seed, device):
    m, mcfg, _ = load_model_from_run(model_dir(cfg, arch, seed), device)
    return m, mcfg


def task_data(cfg, task):
    bcfg = BenchmarkConfig.from_dict(cfg["data"])
    return bcfg, build_phase2_cf(bcfg, task["n_pairs"], task.get("n_distractors", 0), cfg.get("split_sizes"))


def rule_json(r):
    return dict(name=r.name, cells=r.spec(), provenance=dict(r.provenance))


def rule_from_json(d):
    return make_rule([tuple(c) for c in d["cells"]], d.get("name", ""), **d.get("provenance", {}))


def jaccard(a, b):
    a, b = set(map(tuple, a)), set(map(tuple, b))
    return len(a & b) / max(1, len(a | b))


# ------------------------------------------------------------------ per-model discovery (cached)
def discover(cfg, arch, seed, task, data, gen_cfg, device, out_dir, log):
    path = out_dir / "discovery" / f"{arch}_seed{seed}.json"
    if path.exists():
        out = json.loads(path.read_text())
        if set(heuristic_rules(1)) - set(out["heuristic_disc_se"]):  # heuristics added after caching: score on the same disc split
            model, _ = load(cfg, arch, seed, device)
            missing = {k: v for k, v in heuristic_rules(model.n_layer).items() if k not in out["heuristic_disc_se"]}
            ev2 = Evaluator(model, gen_cfg, device, CostMeter(device), task["n_pairs"], cfg.get("spc", 16))
            out["heuristic_disc_se"].update(ev2.se(missing, data["disc"], "source_discovery", "heur"))
            out.setdefault("heuristic_disc_se_added_later", []).extend(sorted(missing))
            write_json(path, out)
            log(f"[transfer] added heuristics {sorted(missing)} to cached discovery {arch} seed{seed} {task['name']}")
        return out
    model, _ = load(cfg, arch, seed, device)
    g = cfg["greedy"]
    meter = CostMeter(device)
    ev = Evaluator(model, gen_cfg, device, meter, task["n_pairs"], cfg.get("spc", 16))
    t0 = time.time()
    rule, trace = greedy_discover(ev, data["disc"], "source_discovery", f"{arch}{seed}/disc",
                                  g["max_cells"], g["min_gain"], name="greedy_full", prefilter_k=g.get("prefilter_k"))
    rule = rule.with_cells(rule.cells, "greedy_full", model=f"{arch}_seed{seed}", split="disc", task=task["name"])
    out = dict(arch=arch, seed=seed, task=task["name"], rule=rule_json(rule), trace=trace,
               cost=meter.summary(flops_per_token(model, ev.T, device)), seconds=time.time() - t0)
    # within-seed noise floor: greedy on bootstrap resamples of the disc split
    rng = np.random.default_rng(cfg.get("bootstrap_seed", 0) + 1000 * seed)
    boots = []
    for b in range(cfg["bootstrap"]["n"]):
        idx = rng.integers(0, len(data["disc"]), len(data["disc"]))
        res = [dict(data["disc"][i], scenario_id=k) for k, i in enumerate(idx)]  # re-id duplicates
        r, _ = greedy_discover(ev, res, "source_discovery", f"{arch}{seed}/boot{b}", g["max_cells"], g["min_gain"],
                               prefilter_k=g.get("prefilter_k"))
        boots.append(r.spec())
    out["bootstrap_rules"] = boots
    out["bootstrap_jaccard_to_full"] = [jaccard(b, out["rule"]["cells"]) for b in boots]
    out["bootstrap_pairwise_jaccard"] = [jaccard(boots[i], boots[j]) for i in range(len(boots)) for j in range(i + 1, len(boots))]
    # prefilter validity: full exact greedy (no prefilter) on selected seeds, analysis cost only
    if g.get("prefilter_k") is not None and seed in g.get("validate_exact_seeds", []):
        t1 = time.time()
        re_, tr_ = greedy_discover(Evaluator(model, gen_cfg, device, CostMeter(device), task["n_pairs"], cfg.get("spc", 16)),
                                   data["disc"], "source_discovery", f"{arch}{seed}/exact", g["max_cells"], g["min_gain"])
        out["prefilter_validation"] = dict(exact_rule=re_.spec(), exact_trace=tr_, jaccard=jaccard(re_.spec(), out["rule"]["cells"]),
                                           exact_se=tr_[-1]["se"], prefilter_se=trace[-1]["se"], seconds=time.time() - t1)
        log(f"[transfer] prefilter check {arch} seed{seed} {task['name']}: jaccard={out['prefilter_validation']['jaccard']:.2f} "
            f"se exact={tr_[-1]['se']:.3f} prefilter={trace[-1]['se']:.3f}")
    # AtP validity: AtP cell scores vs exact single-cell donor effects (disc split; analysis meter)
    am = CostMeter(device)
    ev2 = Evaluator(model, gen_cfg, device, am, task["n_pairs"], cfg.get("spc", 16))
    atp = ev2.atp_cell_scores(data["disc"], "source_discovery", "atpval")
    cells = present_cells(ev2, data["disc"])
    exact = ev2.evaluate([(f"{r}|{l}", make_rule([(r, l)]), "donor") for r, l in cells], data["disc"], "source_discovery", "atpval")
    out["atp_validation"] = [dict(cell=f"{r}|{l}", atp=atp[(r, l)], exact_d_logodds=float(exact[f"{r}|{l}"]["d_logodds"].mean()),
                                  exact_se=float(exact[f"{r}|{l}"]["se"].mean())) for r, l in cells]
    # source-side heuristic selection (E*): SE of each architecture-only heuristic on the disc split
    out["heuristic_disc_se"] = ev2.se(heuristic_rules(model.n_layer), data["disc"], "source_discovery", "heur")
    out["seconds_total"] = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    log(f"[transfer] discovered {arch} seed{seed} {task['name']}: {rule.spec()} se={trace[-1]['se']:.3f} ({out['seconds_total']:.0f}s)")
    return out


# ------------------------------------------------------------------ per-target evaluation
def run_target(cfg, arch, tseed, sources, task, data, gen_cfg, device, disc, rnd, log):
    model, _ = load(cfg, arch, tseed, device)
    spc = cfg.get("spc", 16)
    L = model.n_layer
    evm = CostMeter(device)  # evaluation-only meter for this target
    ev = Evaluator(model, gen_cfg, device, evm, task["n_pairs"], spc)
    conf = data["confirm"]
    fpt = flops_per_token(model, ev.T, device)
    evals: list = []  # (condition dict, rule or "ones", source)
    full = make_rule(all_cells(L), "all_memory")
    base = dict(arch=arch, target=tseed, task=task["name"])

    def add(rule, source, **meta):
        evals.append((dict(base, **meta), rule, source))

    add(make_rule([]), "donor", method="none", regime="control", source_seed=-1)
    add(full, "orig", method="sham", regime="control", source_seed=-1)
    add(full, "donor", method="whole_donor", regime="L", source_seed=-1)
    add(full, "cf", method="whole_cf", regime="M", source_seed=-1)
    for n, h in heuristic_rules(L).items():
        add(h, "donor", method=n, regime="E", source_seed=-1)
        add(h, "cf", method=n + "|cf", regime="E", source_seed=-1)
    own = rule_from_json(disc[(arch, tseed)]["rule"])
    add(own, "donor", method="D_target_greedy", regime="D", source_seed=-1)
    add(own, "zero", method="D_target_greedy|ablation", regime="D", source_seed=-1)
    costs = []
    for s in sources:
        src = rule_from_json(disc[(arch, s)]["rule"])
        add(src, "donor", method="A_zero_shot", regime="A", source_seed=s)
        add(src, "cf", method="A_zero_shot|cf", regime="A", source_seed=s)
        add(src, "zero", method="A_zero_shot|ablation", regime="A", source_seed=s)
        for c in control_rules(src, L, cfg["control_draws"], seed=10_000 * tseed + s):
            nm, d = c.name.split("#")
            add(c, "donor", method=nm, regime="control", source_seed=s, rep=int(d))
    # few-shot calibration (identical calibration subsets for I and J)
    for b in cfg["calib_budgets"]:
        reps = cfg["calib_reps"] if b < len(data["calib"]) else 1
        for rep in range(reps):
            r = np.random.default_rng(rnd + 7919 * tseed + 131 * b + rep)
            sub = [data["calib"][i] for i in sorted(r.choice(len(data["calib"]), size=min(b, len(data["calib"])), replace=False))]
            m = CostMeter(device)
            evc = Evaluator(model, gen_cfg, device, m, task["n_pairs"], spc)
            rj, _ = atp_prefix_discover(evc, sub, "target_adaptation", f"t{tseed}/calib", cfg["atp_prefix"]["kmax"])
            costs.append(dict(base, method="J_target_only", source_seed=-1, budget=b, rep=rep, n_cells=len(rj),
                              **_flat(m.summary(fpt)["target_adaptation"])))
            add(rj, "donor", method="J_target_only", regime="J", source_seed=-1, budget=b, rep=rep)
            for s in sources:
                src = rule_from_json(disc[(arch, s)]["rule"])
                m = CostMeter(device)
                evc = Evaluator(model, gen_cfg, device, m, task["n_pairs"], spc)
                ri, info = source_init_calibrate(evc, src, sub, "target_adaptation", f"t{tseed}/calib")
                costs.append(dict(base, method="I_source_init", source_seed=s, budget=b, rep=rep, n_cells=len(ri), choice=info["choice"],
                                  **_flat(m.summary(fpt)["target_adaptation"])))
                add(ri, "donor", method="I_source_init", regime="I", source_seed=s, budget=b, rep=rep)
    # evaluate on the confirmation split (deduplicated by (cells, source))
    uniq: dict = {}
    for meta, rule, source in evals:
        key = (rule if rule == "ones" else rule.cells, source)
        uniq.setdefault(key, (f"r{len(uniq)}", rule, source))
    t0 = time.time()
    res = ev.evaluate(list(uniq.values()), conf, "evaluation", f"t{tseed}/confirm")
    rows = []
    for meta, rule, source in evals:
        k = uniq[(rule if rule == "ones" else rule.cells, source)][0]
        v = res[k]
        cells = [] if rule == "ones" else rule.spec()
        for i in range(len(v["scenario_id"])):
            rows.append(dict(meta, patch_source=source, n_cells=len(cells), cells=json.dumps(cells),
                             **{f: float(v[f][i]) for f in v}))
    log(f"[transfer] {arch} target seed{tseed} {task['name']}: {len(uniq)} unique conditions x {len(conf)} scenarios ({time.time() - t0:.0f}s eval)")
    ecost = dict(base, **_flat(evm.summary(fpt)["evaluation"]), n_conditions=len(uniq))
    return rows, costs, ecost


def _flat(d):
    return {k: v for k, v in d.items()}


def run(cfg, rnd_round, log=print):
    device = get_device(cfg.get("device", "auto"))
    run_dir = resolve(cfg["run_dir"])
    for task in cfg["tasks"]:
        out_dir = run_dir / "transfer" / task["name"]
        bcfg, data = task_data(cfg, task)
        gen_cfg = bcfg.gen
        for arch in cfg["archs"]:
            if rnd_round == "dev":
                pairs = {t: [s for s in cfg["dev_seeds"] if s != t] for t in cfg["dev_seeds"]}
            else:
                pairs = {t: list(cfg["dev_seeds"]) for t in cfg["confirm_seeds"]}
            need = sorted(set(pairs) | {s for v in pairs.values() for s in v})
            disc = {(arch, s): discover(cfg, arch, s, task, data, gen_cfg, device, out_dir, log) for s in need}
            res_path = out_dir / f"results_{rnd_round}_{arch}.csv.gz"
            if res_path.exists():
                log(f"[transfer] skip {res_path.name} (exists)")
                continue
            rows, costs, ecosts = [], [], []
            for t, srcs in pairs.items():
                r, c, e = run_target(cfg, arch, t, srcs, task, data, gen_cfg, device, disc, cfg.get("calib_seed", 0), log)
                rows += r
                costs += c
                ecosts.append(e)
            pd.DataFrame(rows).to_csv(res_path, index=False, float_format="%.5g")
            pd.DataFrame(costs).to_csv(out_dir / f"costs_{rnd_round}_{arch}.csv", index=False)
            pd.DataFrame(ecosts).to_csv(out_dir / f"eval_costs_{rnd_round}_{arch}.csv", index=False)
            log(f"[transfer] wrote {res_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, parse_overrides(a.overrides))
    run(cfg, cfg.get("round", "dev"))


if __name__ == "__main__":
    main()
