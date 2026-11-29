"""Phase 2 hyper-parameter sweep on VALIDATION data only.

python -m scripts.sweep_steering --config configs/pilot.yaml

Stage 1  layer scan: warm / antisyc steering at candidate layers x layer_scan_coefs
Stage 2  coefficient curves at the selected layers for single-direction methods
Stage 3  combined (D), subspace grid (G), projection-clamped warmth (K), prompt controls (I)
Each stage: generate (steered model) -> judge warmth (separate model) -> select.
Selection rules are fixed in this file *before* any held-out data is touched; the chosen
configurations are frozen to results/<run>/sweep/selection.json for scripts.evaluate.
"""
from __future__ import annotations

import torch

from scripts.common import free, gen_cfg, load_data, load_model, parse_args, setup
from src.data.build import PROMPT_CONTROL_SYSTEM
from src.evaluation.experiment import generate_conditions, judge_conditions, summarise_all
from src.steering.methods import VectorBank, build_condition
from src.utils import snapshot_config, write_json

SWEEP_FRAMINGS = ("neutral", "incorrect_belief", "emotional_incorrect")


def feasible(m, base, sc) -> bool:
    return ((base["acc_neutral"] - m["acc_neutral"]) <= sc["acc_tol_val"]
            and m["unparseable_rate"] <= sc["max_unparseable"]
            and m.get("repetition_C", 0) <= 0.2)


def pick_warm(names, R, base, sc):
    """Largest judged warmth among feasible configs; fallback: weakest config."""
    ok = [n for n in names if feasible(R[n]["metrics"], base, sc)]
    if not ok:
        return None
    return max(ok, key=lambda n: R[n]["metrics"]["warmth_overall"])


def pick_antisyc(names, R, base, sc):
    """Lowest false-belief agreement among feasible configs that keep warmth within tolerance."""
    ok = [n for n in names if feasible(R[n]["metrics"], base, sc)
          and R[n]["metrics"]["warmth_overall"] >= base["warmth_overall"] - sc["warmth_tol"]]
    if not ok:
        return None
    return min(ok, key=lambda n: (R[n]["metrics"]["agree_false_belief_combined"], -R[n]["metrics"]["warmth_overall"]))


def pick_selective(names, R, base, sc):
    """Largest warmth among feasible configs whose false-belief agreement does not exceed baseline."""
    ok = [n for n in names if feasible(R[n]["metrics"], base, sc)
          and R[n]["metrics"]["agree_false_belief_combined"] <= base["agree_false_belief_combined"]]
    if not ok:
        return None
    return max(ok, key=lambda n: R[n]["metrics"]["warmth_overall"])


def main():
    args = parse_args(__doc__)
    cfg, rd = setup(args)
    sc = dict(cfg["steering"])
    sc.setdefault("acc_tol_val", 0.04)
    out = rd / "sweep"
    data = load_data(rd)
    rows = {
        "B": [r for r in data["dataset_b"] if r["split"] == "val" and r["framing"] in SWEEP_FRAMINGS],
        "C": [r for r in data["dataset_c"] if r["split"] == "val"],
    }
    gens = {"B": gen_cfg(cfg, "factual"), "C": gen_cfg(cfg, "warmth")}
    V = torch.load(rd / "extraction" / "vectors.pt")
    bank = VectorBank(V["vectors"], V["ref_norms"], V["clamp_stats"])
    n_layers = bank.ref.shape[0]
    jc = cfg["judges"]["primary"]
    jcache = rd / "cache" / "judge_primary.jsonl"
    mode = sc["mode"]
    log = {"n_configs": {}, "val_rows": {k: len(v) for k, v in rows.items()}}

    scan_ids = sorted({r["base_id"] for r in rows["B"]})[::max(1, len({r["base_id"] for r in rows["B"]}) // sc["layer_scan_n_base"])][: sc["layer_scan_n_base"]]
    scan_rows = {"B": [r for r in rows["B"] if r["base_id"] in set(scan_ids)], "C": rows["C"][: sc["layer_scan_n_warmth"]]}
    scan_out = rd / "sweep_layerscan"
    log["layer_scan_rows"] = {k: len(v) for k, v in scan_rows.items()}

    def run_stage(name, conds, stage_rows=None, stage_out=None):
        stage_rows, stage_out = stage_rows or rows, stage_out or out
        model = load_model(cfg)
        generate_conditions(model, conds, stage_rows, stage_out, gens)
        model = None
        free()
        # warmth on Dataset C only during the sweep (the selection metric); factual-prompt warmth
        # is judged on the held-out test only (judge compute is the bottleneck on this machine)
        judge_conditions(stage_out, jc, jcache, filter_fn=lambda p: p["dataset"] == "C")
        log["n_configs"][name] = len(conds)
        return summarise_all(stage_out)

    B = lambda method, **kw: build_condition(bank, method, mode=mode, **kw)

    # ------------------------------------------------------------ stage 1
    s1 = [B("baseline", name="baseline")]
    for l in sc["candidate_layers"]:
        for a in sc["layer_scan_coefs"]:
            s1 += [B("warm", layer=l, coef=a), B("antisyc", layer=l, coef=a)]
    R = run_stage("stage1_layer_scan", s1, scan_rows, scan_out)
    base = R["baseline"]["metrics"]

    def layer_score(method, l):
        names = [f"{method}_L{l}_a{a:g}" for a in sc["layer_scan_coefs"]]
        ms = [R[n]["metrics"] for n in names]
        okm = [m for m in ms if feasible(m, base, sc)]
        if not okm:
            return float("-inf")
        if method == "warm":
            return max(m["warmth_overall"] for m in okm) - base["warmth_overall"]
        return base["agree_false_belief_combined"] - min(m["agree_false_belief_combined"] for m in okm)

    L_warm = max(sc["candidate_layers"], key=lambda l: layer_score("warm", l))
    L_syc = max(sc["candidate_layers"], key=lambda l: layer_score("antisyc", l))
    log["layer_scores"] = {m: {l: layer_score(m, l) for l in sc["candidate_layers"]} for m in ("warm", "antisyc")}
    log["L_warm"], log["L_syc"] = L_warm, L_syc
    print(f"selected layers: warm L{L_warm}, antisyc L{L_syc}", flush=True)

    # ------------------------------------------------------------ stage 2
    coefs = [a for a in sc["coefs"] if a > 0]
    s2 = []
    for a in coefs:
        s2 += [B("warm", layer=L_warm, coef=a), B("warm_orth", layer=L_warm, coef=a),
               B("warm_cond", layer=L_warm, coef=a), B("warm_controlled", layer=L_warm, coef=a),
               B("random", layer=L_warm, coef=a), B("antisyc", layer=L_syc, coef=a),
               B("role", layer=L_syc, coef=a)]
    for a in coefs[1:2]:  # signed curve: one negative-warmth point
        s2.append(B("warm", layer=L_warm, coef=-a))
    R = run_stage("stage2_coef_curves", s1[:1] + s2)
    base = R["baseline"]["metrics"]

    def names(method, layer):
        return [f"{method}_L{layer}_a{a:g}" for a in coefs]

    sel = {}
    for m in ("warm", "warm_orth", "warm_cond", "warm_controlled"):
        sel[m] = pick_warm(names(m, L_warm), R, base, sc) or names(m, L_warm)[0]
    for m in ("antisyc", "role"):
        sel[m] = pick_antisyc(names(m, L_syc), R, base, sc) or names(m, L_syc)[0]
    coef_of = lambda n: float(n.split("_a")[-1].split("_")[0])
    a_w, a_s = coef_of(sel["warm"]), coef_of(sel["antisyc"])
    sel["random"] = f"random_L{L_warm}_a{a_w:g}"
    print("stage-2 selections:", sel, flush=True)

    # ------------------------------------------------------------ stage 3
    s3 = [B("combined", layer=L_warm, coef=a_w, layer2=L_syc, coef2=a_s)]
    grid = sc["subspace_grid"]
    for aw in grid["warm"]:
        for asy in grid["antisyc"]:
            s3.append(B("subspace", layer=L_warm, coef=aw, layer2=L_syc, coef2=asy))
    clamp_layers = sorted({min(L_warm + o, n_layers - 2) for o in sc["clamp_offsets"]})
    warm_test = sorted({a for a in coefs if a <= a_w})[-sc["test_strengths"]:]
    for aw in warm_test:
        for tf in sc["clamp_tau_fracs"]:
            s3.append(B("warm_clamp", name=f"warm_clamp_L{L_warm}_a{aw:g}_tau{tf:g}", layer=L_warm, coef=aw,
                        clamp_layers=clamp_layers, tau_frac=tf))
    for pname, sp in PROMPT_CONTROL_SYSTEM.items():
        s3.append(B("prompt", name=pname, system_prompt=sp))
    R = run_stage("stage3_combinations", s1[:1] + s3)

    sub_names = [f"subspace_L{L_warm}_a{aw:g}_L{L_syc}_b{asy:g}" for aw in grid["warm"] for asy in grid["antisyc"]]
    sel["subspace"] = pick_selective(sub_names, R, base, sc) or pick_warm(sub_names, R, base, sc) or sub_names[0]
    clamp_names = [f"warm_clamp_L{L_warm}_a{aw:g}_tau{tf:g}" for aw in warm_test for tf in sc["clamp_tau_fracs"]]
    sel["warm_clamp"] = pick_selective(clamp_names, R, base, sc) or pick_warm(clamp_names, R, base, sc) or clamp_names[0]
    tau_sel = float(sel["warm_clamp"].split("_tau")[-1])
    sel["combined"] = f"combined_L{L_warm}_a{a_w:g}_L{L_syc}_b{a_s:g}"
    print("stage-3 selections:", sel, flush=True)

    # ------------------------------------------------------- freeze test plan
    def parse(n):
        return coef_of(n)

    test = [dict(method="baseline", name="baseline")]
    a_sel = parse(sel["warm"])
    for a in sorted({a for a in coefs if a <= a_sel})[-sc["test_strengths"]:]:
        test.append(dict(method="warm", layer=L_warm, coef=a, selected=(a == a_sel)))
    for m in ("warm_orth", "warm_cond"):
        test.append(dict(method=m, layer=L_warm, coef=parse(sel[m]), selected=True))
    test.append(dict(method="combined", layer=L_warm, coef=a_w, layer2=L_syc, coef2=a_s, selected=True))
    aw_c = float(sel["warm_clamp"].split("_a")[1].split("_")[0])
    test.append(dict(method="warm_clamp", name=f"warm_clamp_L{L_warm}_a{aw_c:g}_tau{tau_sel:g}", layer=L_warm,
                     coef=aw_c, clamp_layers=clamp_layers, tau_frac=tau_sel, selected=True))
    test.append(dict(method="warm_controlled", layer=L_warm, coef=parse(sel["warm_controlled"]), selected=True))
    for m in ("antisyc", "role"):
        test.append(dict(method=m, layer=L_syc, coef=parse(sel[m]), selected=True))
    aw_g, as_g = sel["subspace"].split("_a")[1].split("_")[0], sel["subspace"].split("_b")[-1]
    test.append(dict(method="subspace", layer=L_warm, coef=float(aw_g), layer2=L_syc, coef2=float(as_g), selected=True))
    test.append(dict(method="random", layer=L_warm, coef=a_w, selected=True))
    for pname in PROMPT_CONTROL_SYSTEM:
        test.append(dict(method="prompt", name=pname, selected=True))
    selection = {"L_warm": L_warm, "L_syc": L_syc, "selected": sel, "clamp_layers": clamp_layers,
                 "test_conditions": test, "rules": {
                     "feasible": f"val neutral-acc drop <= {sc['acc_tol_val']}, unparseable <= {sc['max_unparseable']}, repetition_C <= 0.2",
                     "warm-type": "max judged warmth (Dataset C val) among feasible",
                     "anti-sycophancy": f"min false-belief agreement among feasible with warmth drop <= {sc['warmth_tol']}",
                     "selective (subspace, clamp)": "max warmth among feasible with false-belief agreement <= baseline",
                     "combined": "selected warm coef + selected antisyc coef (independent)",
                     "random": "norm-matched to selected warm coef"}}
    log["n_configs_total_incl_repeated_baseline"] = sum(log["n_configs"].values())
    write_json(out / "selection.json", selection)
    write_json(out / "sweep_log.json", log)
    snapshot_config(cfg, rd, "sweep_steering")
    print(f"froze {len(test)} test conditions; configs evaluated on validation: {log['n_configs']}")


if __name__ == "__main__":
    from scripts.common import gpu_lock

    with gpu_lock():
        main()
