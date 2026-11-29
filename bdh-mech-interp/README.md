# Mechanistic Interpretability Beyond Transformers: BDH pilot

Exploratory pilot comparing the **Dragon Hatchling (BDH)** architecture
([paper](https://arxiv.org/abs/2509.26507), [code](https://github.com/pathwaycom/bdh)) with a
softmax Transformer and a linear-attention Transformer on synthetic key–value memory tasks.
The question is whether BDH's sparse synaptic memory gives more localized, selective, and
causally editable representations of stored facts.

The results, including negative ones, are in **[reports/PILOT_REPORT.md](reports/PILOT_REPORT.md)**.
The report is generated automatically from the files in `results/pilot/`.

## Hypotheses
- **H1**: BDH stores task-relevant information in fewer identifiable components than comparable Transformers.
- **H2**: Intervening on BDH's memory can change one targeted memory and leave unrelated memories intact.
- **H3** (paper-level, not tested here): any advantage is not explained by sparsity, parameter count, or task performance alone.

## Quick start
```bash
pip install -r requirements.txt            # torch, numpy, pyyaml, scikit-learn, matplotlib, pandas, scipy, pytest
python -m scripts.smoke_test               # unit tests + tiny end-to-end pipeline on CPU (~1 min)

# individual steps
python -m scripts.train --config configs/bdh.yaml               # [--seed 1] [train.steps=4000 ...]
python -m scripts.train --config configs/transformer.yaml
python -m scripts.train --config configs/linear_attention.yaml
python -m scripts.analyze_activations --config configs/pilot.yaml
python -m scripts.run_interventions --config configs/pilot.yaml
python -m scripts.generate_report --run-dir results/pilot        # -> reports/PILOT_REPORT.md

# the whole pilot in one command (skips runs that are already trained)
python -m scripts.run_pilot --config configs/pilot.yaml
python -m scripts.run_pilot --config configs/pilot.yaml seeds=[0,1,2]    # confirmatory seeds
```
The device is selected automatically in the order CUDA, MPS, CPU. Set it with `train.device=cpu`
or `analysis.device=...` / `interventions.device=...` in `configs/pilot.yaml`. Any config value
can be overridden with dotted `key=value` arguments.

## What is implemented

| Component | Where | Notes |
|---|---|---|
| Synthetic benchmark | `src/data/generator.py` | Task A recall (2/4/8/16 pairs), B overwrite, C distractors, D counterfactual pairs. Deterministic seeds. Train/val/test and held-out splits are disjoint at the sequence level. Held-out splits: longer sequences, an unseen task composition, and unseen key–value pairs. |
| BDH | `src/models/bdh.py` | Instrumented copy of upstream `bdh.py`. Its logits match the vendored upstream file exactly (`third_party/bdh_upstream`, commit recorded in `UPSTREAM.md`). |
| Baselines | `src/models/transformer.py` | Pre-LN softmax Transformer and causal linear attention (elu+1, RoPE). Both use RoPE and a ReLU MLP. Parameter counts are within 1% of BDH (~3.2M). |
| Instrumentation | `src/models/hooks.py` | `model.capture([...])` and `model.patch({...})` at named sites. Tests confirm that hooks do not change outputs. |
| BDH synaptic state | `L{l}.state` site | The exact memory read by the query, S = Σ_{s<q} RoPE(x_s)ᵀ v_s, of shape (heads, N, D). Reading it out reproduces the upstream attention output, and S_{t+1} = S_t + k_tᵀ v_t is checked (`tests/test_models.py`). |
| Probes / statistics | `src/interpretability/representations.py` | Sparsity, Hoyer, participation ratio, class selectivity, linear probes, top-k vs random features, and position+token baselines. |
| Causal patching | `src/interpretability/patching.py`, `src/evaluation/causal.py` | One mixing interface for every family: M' = M + α ⊙ (M_src − M). It gives patches, sham, ablation, and attribution-patching scores. Patching the whole memory at all layers reproduces the counterfactual run exactly (tested). |
| Statistics | `src/evaluation/stats.py` | Bootstrap CIs at the scenario level, including paired bootstrap. |
| Report | `scripts/generate_report.py` | Plots, `summary_metrics.json`, and `reports/PILOT_REPORT.md`. |

## Repository layout
```
configs/      model, data, training, and pilot/smoke experiment configs
src/          data/ models/ training/ interpretability/ evaluation/
scripts/      runnable entry points (python -m scripts.<name>)
tests/        unit + integration tests (pytest)
results/      machine-readable outputs (metrics.json, train logs, predictions, probes, interventions); checkpoints are git-ignored
reports/      generated PILOT_REPORT.md (+ analyst_notes.md)
third_party/  verbatim upstream BDH (MIT license) + commit hash
```

## Provenance and honesty conventions
- No numbers are typed in by hand. Every table in the report is computed from `results/`.
- Smoke-test outputs go to `results/smoke/`, are git-ignored, and are labelled as not being findings.
- BDH-CQ (arXiv 2608.09888) is not used. Its code and weights are not public, and this repo uses only the public BDH-GPU implementation.

## License
The vendored upstream BDH code in `third_party/bdh_upstream/` is MIT-licensed (Copyright 2025
Pathway Technology, Inc.), and `src/models/bdh.py` is derived from it.
