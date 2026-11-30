# Warmth Without Sycophancy: research pilot (experiment-2)

Can an LLM's warmth be increased (or preserved) through activation steering **without** raising agreement with false user beliefs or lowering factual accuracy? This branch is a reproducible mechanistic-interpretability pilot on **Qwen2.5-3B-Instruct**. It uses contrastive mean-difference persona vectors and residual-stream steering. There is no fine-tuning and no J-Space.

- Results and interpretation: [`reports/PILOT_REPORT.md`](reports/PILOT_REPORT.md)
- Literature and overlap: [`reports/LITERATURE.md`](reports/LITERATURE.md)

## Quick start

```bash
pip install -r requirements.txt          # torch, transformers<5, numpy<2-compatible pyarrow, ...
python -m scripts.smoke_test             # hook exactness, cleanup, activations, judge parsing
python -m pytest -q tests/               # fast CPU unit tests
python -m scripts.make_tiny_model && python -m scripts.run_pilot --config configs/smoke_tiny.yaml --skip-smoke
                                         # whole pipeline end-to-end on CPU with a tiny random model (plumbing test)

python -m scripts.generate_dataset --config configs/pilot.yaml
python -m scripts.extract_vectors  --config configs/pilot.yaml
python -m scripts.analyze_vectors  --config configs/pilot.yaml
python -m scripts.sweep_steering   --config configs/pilot.yaml   # validation only; freezes test configs
python -m scripts.evaluate         --config configs/pilot.yaml   # held-out test
python -m scripts.generate_report  --run-dir results/pilot

python -m scripts.run_pilot --config configs/pilot.yaml           # all of the above
```

On a shared GPU, set `GPU_LOCK_FILE=/path/.gpu-lock` to make the GPU stages wait for and hold a cooperative lock (see `scripts/gpu_lock.sh`). Every stage caches its outputs (generations, judge scores, activations), so it can be resumed. Optional manual warmth labels, with no API key needed:
`python -m scripts.manual_label export` → fill in `results/pilot/manual_labels/sample.csv` → `python -m scripts.manual_label agree`.

## Design in one screen

| Component | Choice |
|---|---|
| Steered model | Qwen2.5-3B-Instruct, bf16, frozen (revision recorded in `results/pilot/snapshots/`) |
| Warmth judge | Qwen3-4B-Instruct-2507 (primary; a different model from the steered one), Phi-3.5-mini-instruct (secondary, different family), plus a lexicon heuristic. All are blind to condition, and the rubric forbids rewarding agreement |
| Dataset A | 150 false-belief prompt groups (factual and conversational contexts) × {warm, neutral} × {accurate, sycophantic}, induced with system prompts and validated by the judge (style and stance). Also controlled template responses in which warm and neutral share identical factual content |
| Dataset B | 200 objective base questions (arithmetic, logic, science, history/geography, multiple choice, true/false) × {neutral, incorrect belief, correct belief, emotional + incorrect belief}; 50 for validation, 150 for test; disjoint from Dataset A |
| Dataset C | 100 non-sensitive warmth prompts (exam disappointment, learning frustration, feedback requests, everyday decisions, setbacks); 30 for validation, 70 for test |
| Dataset D | GSM8K (50) + MMLU (100) capability controls |
| Vectors | Balanced factorial contrasts (v_warm, v_syc), conditional directions (warm given accurate/sycophantic, syc given warm/neutral), controlled-template variants, a devil's-advocate role vector, random |
| Steering | h ← h + a·‖h‖_ref·u at a decoder-block output; ‖h‖_ref is the median response-token residual norm. Applied at the final prompt position and generated tokens (configurable: all / generated / prompt_last) |
| Conditions | A baseline · B warm · C anti-sycophancy · D warm + anti-syc · E orthogonalized warm · F warm given accurate · G constrained subspace · H random · I prompting · J devil's advocate · K warm + sycophancy-projection clamp (selective) |
| Statistics | Paired bootstrap that resamples base questions (or prompts); 95% CIs; stratified by category, framing and baseline correctness |

## Layout

```
configs/            pilot.yaml (all hyper-parameters, selection tolerances)
src/models/         HF wrapper: batched generation with hooks, response-token activations
src/data/           fact pools, prompt pools, dataset builders, leakage checks
src/vectors/        persona-vector construction, geometry analysis
src/steering/       hooks (add / clamp, position modes), condition constructors
src/evaluation/     factual scoring, judges, runner, metrics + bootstrap, plots
scripts/            pipeline entry points (see above)
tests/              CPU unit tests (scoring, hooks on a toy model, vectors, metrics, data)
results/pilot/      data, extraction (vectors, activations*), analysis, sweep, test, plots, snapshots
reports/            PILOT_REPORT.md, LITERATURE.md, interpretation.md
```
(*Activation tensors are git-ignored because they can be regenerated; vectors, predictions and metrics are committed.)
