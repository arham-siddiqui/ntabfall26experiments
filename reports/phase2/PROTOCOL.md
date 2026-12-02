# Phase 2 Protocol: Discover Once, Interpret Many (viability round)

Status: FROZEN (2026-12-01, after the development round and before any confirmation-seed model was analysed; the freezing commit is the first commit containing this line)

This protocol governs the first, cheapest Phase-2 experiment: cross-seed transfer of causal memory-localization rules between independently trained BDH and softmax-Transformer models. Everything not listed under "Viability round" is planned, not executed (Section 9). Settings fixed here are mirrored in `configs/phase2/transfer_pilot.yaml`. Any change after freezing is logged as a dated amendment in Section 10, and the affected analyses are labelled exploratory.

## 1. Questions for this round

1. **Replication.** Does the Phase-1 token-locality finding replicate on fresh seeds? The finding was that patching the target value token's memory at all layers transfers the fact (BDH 100/100/99.7%; Transformer 85/0/80%).
2. **Value of source knowledge.** Does a localization rule discovered on one model help on an independently trained model of the same architecture?
3. **Trivial heuristics.** Is any advantage explained by architecture-only token-role heuristics that need no source model?
4. **Rediscovery cost.** How much target-specific computation is needed to reach the target-specific reference?
5. **Next experiment.** Which experiment would most decisively resolve the remaining uncertainty?

Hypotheses addressed: H1 (cross-seed reproducibility), H2 (transferability) and H3 (discovery cost). H4 (architectural cause) and H5 (generalization) are not addressed in this round.

## 2. Models and seeds

| Role | Seeds | Use |
|---|---|---|
| Development / source | 0, 1, 2 (Phase-1 models, already inspected) | Source-rule discovery; exploratory within-development transfer (all ordered pairs s ≠ t) |
| Confirmation targets | 1000, 1001 (fresh; trained with the unchanged Phase-1 configs) | Targets only; analysed once, after this protocol is frozen |

- **Architectures:** BDH (pilot config, 3.16M params) and softmax Transformer (pilot config, 3.18M params). Both use identical data, optimiser (AdamW β = (0.9, 0.95), weight decay 0.1), schedule and early stopping (`configs/train_defaults.yaml`).
- **Training seed:** it sets both initialization and data order. Separating the two is planned (Section 9).
- **Behavioural eligibility:** test accuracy ≥ 0.95. A model that fails is reported and excluded.
- **Linear attention:** excluded from this round. The Phase-1 linear-attention models (≈75% test accuracy) fail eligibility, and repairing the baseline is planned (Section 9).
- **Statistical unit:** the independently trained model. The confirmation round has 2 targets per architecture and 3 sources, so architecture contrasts are descriptive effect sizes with per-target values shown. No significance claims are made from this round.

## 3. Benchmark and splits

- **Tasks:**
  - **D4** (primary): 4 stored key–value pairs, no distractors. This matches the Phase-1 setting.
  - **D8** (secondary): 8 stored pairs, no distractors.
- **Splits:** each task has matched original and counterfactual prefixes that differ in one stored value, plus a donor prefix in which the target key holds its counterfactual value and every other key holds a different value. Splits come from `build_phase2_cf` and are pairwise disjoint and disjoint from every Phase-1 scenario. Generation is deterministic, and split hashes are recorded in `audit_*.json`.

| Split | n | Used for |
|---|---|---|
| confirm | 300 | Every reported number (evaluation only; code asserts it is never used for fitting) |
| calib | 500 | Target few-shot calibration pool (regimes I, J) |
| disc | 200 | Source discovery; full target discovery (regime D); bootstrap; AtP validation |
| dev | 200 | Reserved for source-side hyper-parameter selection (unused: all hyper-parameters below are fixed a priori) |

## 4. Interventions and metrics

- **Patch site (Procedure 1):** the token-aligned memory entries (keys and values of all heads, `kv_pos`) at chosen prefix positions and layers.
  - In BDH, the query reads S' = Σ K'ᵀV' rebuilt from patched entries.
  - In the Transformer, the query attends over the patched KV cache.
  - Prefix computations are untouched. Patch values always come from the *same* model's run on the donor (primary) or counterfactual prefix. No activations move between models.
- **Token roles** (from scenario structure only, priority order): bos, tgt_write, tgt_key, tgt_value, post_tgt, post_other, other_write, other_key, other_value, query_tok, fill. A **rule** is a set of (role, layer) cells.
- **Metrics per scenario** (patched memory queried for every stored key):
  - edit: target query returns the intended value.
  - collateral: baseline minus patched accuracy on non-target keys.
  - **selective edit success (SE, primary):** edit and no non-target key lost relative to baseline.
  - non-target margin drop: a sensitive collateral measure.
  - Δlog-odds of intended vs original value.
  - relative perturbation norm.
- **Necessity:** zero-ablation of a rule's cells; reports the drop in target retention.

## 5. Procedures and regimes (fixed a priori)

| Code | Condition | Target-model information used |
|---|---|---|
| none / sham | no patch / patch all memory with its own values | none |
| L / M | whole-memory donor / whole-memory matched counterfactual | none |
| E1–E4 | architecture-only heuristics: tgt_value at all layers; tgt_key+tgt_value at all layers; tgt_value at layers with normalised depth ≥ 0.5; WRITE+key+value at all layers | none |
| E5 | tgt_value + post_tgt at all layers (dev-informed, added before freezing; Section 10) | none |
| A | zero-shot transfer of the source rule | none |
| C | random cells, count-matched to the source rule (5 draws) | none |
| D-ctrl | random roles at the source rule's layers (5 draws) | none |
| scrambled_roles | source rule with its role labels changed by a random relabelling of all roles; layers kept; redrawn until the rule changes (5 draws) | none |
| scrambled_layers | source rule moved to randomly permuted layers; roles kept; redrawn until the rule changes (5 draws) | none |
| I | source-initialised calibration: keep the source rule unless adding the top-1..4 target-AtP cells or dropping the 1–2 lowest-AtP source cells scores strictly higher SE on the calibration subset | b calibration scenarios |
| J | target-only calibration: AtP-rank cells on the same calibration subset, choose the best nested prefix (≤ 12 cells) by SE (ties → fewer cells) | b calibration scenarios |
| D | full target discovery: greedy forward selection of cells maximising SE on the target's 200 disc scenarios (≤ 8 cells; stop when the gain is < 0.005). Every candidate is scored by exact patching. Step 1 scores all present cells; later steps consider only the 16 best step-1 cells (prefilter, see Section 10) | 200 scenarios, many interventions |

- **Source discovery** uses the same greedy procedure on the source's disc split.
- **Calibration budgets:** b ∈ {1, 5, 10, 25, 50, 100, 500}, with 5 random calibration subsets per budget (1 at b = 500). I and J share the subsets.
- **Fixed hyper-parameters:** greedy (8 cells, 0.005, prefilter 16), J's k_max = 12, I's 4 additions and 2 prunings. All were chosen a priori, not tuned.
- **Not in this round:** regime B (activation alignment) and Procedures 2–3 (functional components, state-only). Raw component-index transfer (F) is also not run, because token-role rules have no index space (planned for native components, Section 9).

**Cost accounting:**
- Every pass is counted by `CostMeter` under source_discovery, target_adaptation or evaluation. Counted items: forward/backward passes and rows/tokens, interventions, scenarios, components inspected, seconds, peak memory, and estimated FLOPs from a measured per-token forward cost (backward = 2× forward).
- Evaluation passes on the confirmation split are reported separately and never counted as discovery.
- Total cost for M targets = source discovery + Σ target adaptation.

## 6. Pre-specified analyses (confirmation round)

Every quantity is computed per target model on the confirm split (D4 primary, D8 secondary) and aggregated as a mean over targets. Per-target values and scenario-bootstrap 95% CIs are shown.

- **R1 (replication):** the exact Phase-1 measurement, `kv_pos_all_layers` / `aligned_value` with the cf source on the Phase-1 cf_test split, run on each confirmation seed.
  - Prediction for BDH: ≥ 95% edit on each fresh seed.
  - No prediction for the Transformer; seed variability is expected.
  - E1 SE under donor transplants is also reported.
- **P1 (H1, reproducibility):**
  - Primary: for each architecture, the mean pairwise Spearman correlation of single-cell normalised effect vectors (signatures over present cells), across all pairs that involve a confirmation model.
  - Secondary:
    - cosine similarity of the write, state and read layer profiles;
    - Jaccard overlap of independently discovered regime-D rules across seeds, against the within-seed bootstrap Jaccard floor (3 bootstrap resamples per model);
    - SD across seeds of SE for E1 and D.
    - Pearson correlation of the same cell-effect vectors (dev-informed secondary; Section 10).
- **P2 (H2, transfer), for each target t and source s:**
  - SE_A(s→t), SE_D(t), transfer gap = SE_D − SE_A, and TE = SE_A / SE_D. TE is computed only when SE_D ≥ 0.20, is not clipped, and is reported with its numerator and denominator.
  - **Value of source knowledge:** SE_A − SE_E*, where E* is the heuristic with the highest SE on the *source* model's disc split. It is chosen on the source side, never on the target.
  - Comparisons against controls C, D-ctrl, scrambled_roles and scrambled_layers.
- **P3 (H3, cost):**
  - SE-versus-budget curves for I and J (mean over subsets).
  - b80, b90 and b95: the smallest budget whose mean SE ≥ 0.80 / 0.90 / 0.95 × SE_D(t). Values are "not reached" when that holds.
  - The counted target-adaptation computations at those budgets.
  - Zero-shot regimes (A, E) cost 0 target-adaptation computations.
- **AtP validity:** for each model, the Spearman correlation between AtP cell scores and exact single-cell donor Δlog-odds on its disc split. This is reported because the few-shot procedures I and J rely on AtP.

## 7. Decision rules (go / no-go for expanding the transfer hypothesis)

Proceed to the expanded study (≥ 10 confirmation seeds per architecture, repaired linear attention, architectural ablations) if at least one holds on D4:

- **A.** BDH's mean zero-shot transfer gap (SE_D − SE_A) is at least 10 pp smaller than the Transformer's, and BDH's gap is smaller on each BDH target than the Transformer's mean gap.
- **B.** At equal SE (90% of SE_D) and SE-defined collateral, BDH needs ≤ ½ the Transformer's estimated target-adaptation FLOPs (forward, intervention and backward rows × tokens × measured per-token cost), using the best of A (0 FLOPs), I or J per architecture.

**Interpretation constraints**, applied regardless of A/B:

- If E* ≥ A for an architecture (within 2 pp), its transfer reflects predictable architectural structure, not knowledge learned from the source model. If BDH's advantage under A/B is fully reproduced by heuristics, the go decision is reported as "go for the reproducibility / predictable-structure question", not for learned-mechanism transfer.
- If R1 fails for BDH (< 95% on any fresh seed), the Phase-1 token-locality claim is reported as not replicated, and the transfer hypothesis is reassessed before any scaling.
- If neither A nor B holds, we report a null transfer result and do not scale the original hypothesis.
- **Ceiling:** if, for an architecture on a task, mean SE_D, SE_A and SE_E* are all ≥ 98%, that task cannot separate source knowledge from a model-free heuristic for that architecture. Any A/B outcome that depends on it is reported as uninformative about learned-mechanism transfer.
- Discovery rules and signatures are compared across seeds only within an architecture; a BDH–Transformer difference in reproducibility is a descriptive contrast between 2 confirmation targets per architecture, not a test.

## 8. Implementation plan (this round)

1. **Audit** (`stage_audit`) on every model:
   - test accuracy and eligibility;
   - checkpoint reload determinism;
   - sham = baseline;
   - whole-memory cf patch = cf run;
   - no dependence on tokens after the query;
   - deterministic scenario generation;
   - git commit, environment and config recorded.

   Existing unit tests cover upstream BDH equivalence, exact state reconstruction and hook cleanup (`tests/`).
2. **Replicate** (`stage_replicate`): the Phase-1 token-locality measurement on each model.
3. **Signatures** (`stage_signatures`): single-cell and per-role token-aligned effects, write (residual at the value token), state (whole native memory per layer) and read (query-position read-out per layer, plus zero-ablation). Computed on 200 confirm scenarios per task.
4. **Transfer** (`scripts/run_transfer.py`): discovery (with bootstrap and AtP validation) for every model, then every condition in Section 5 on every target.
5. **Development round** (seeds 0–2 only), then freeze this protocol, then the **confirmation round**. `run_phase2` refuses `round=confirm` unless this file is committed with `Status: FROZEN`.
6. **Report:** `scripts/generate_phase2_report.py` → `reports/phase2/PILOT_REPORT.md`.

## 9. Planned, not executed in this round

- **Regime B, activation alignment:** orthogonal Procrustes, Hungarian permutation matching, and attention-score matching for heads. The test is whether BDH's non-negative sparse neurons leave only permutation symmetry.
- **Raw component-index transfer and its aligned version** for native memory components (BDH state rows, Transformer KV heads).
- **Procedures 2–3:** functional component descriptors and state-only localization from S plus the query, both with donor-state access and with direct state edits.
- **A DFA-style learned score alignment** as a competitor to regime I.
- **Separating initialization seed from data-order seed.**
- **≥ 10 confirmation seeds per architecture** (if go).
- **Repaired linear attention:** larger state or feature map, normalised variants, plus a weight-shared Transformer, a tied-QK Transformer and a sparsity-controlled Transformer.
- **Extended benchmark:** 16–32 pairs, overwrites, distractor interference, compositional and hierarchical retrieval, and natural-language templates.
- **Architectural ablations** (Phase 6), one property at a time, retrained.
- **Exact or integrated-gradients replacements for AtP** if AtP validity is poor for an architecture.
- **Backup-pathway analysis:** exclude the discovered cells and re-discover.

## 10. Amendments

- **2026-12-01, before freezing, from dev-round timing (no results inspected).** On the M-series GPU an exact cell evaluation over 200 disc scenarios takes about 1.9 s (BDH D4) and 4.85 s (BDH D8). Larger batches were not faster. At these speeds, full exact greedy with 3 bootstrap re-runs would cost about 10 h of BDH source discovery in the dev round alone.
  - **Change:** greedy step 1 still scores every present cell exactly and picks exactly what exact greedy would pick. Steps 2–8 consider only the 16 best remaining step-1 cells, ranked by SE, then mean d_logodds. All candidates are still scored by exact patching. The same procedure is used for source discovery, condition D and the bootstrap noise floor.
  - **Validity check:** on seed 0 of each architecture and task, full exact greedy is also run (analysis cost, not charged to any condition). The report includes its rule, SE and Jaccard similarity to the prefiltered rule.
- **2026-12-01, before freezing, dev-round bug in a control.** The original scrambled control permuted a rule's roles across its own layers. All three BDH D4 dev rules use a single role (tgt_value at layers 2–5), so that permutation was the identity and the control equalled the source rule. It is replaced by scrambled_roles and scrambled_layers (table above), which are guaranteed to change the rule. The superseded BDH D4 dev target results are kept in results/phase2/pilot/superseded/ and are not reported.
- **2026-12-01, before freezing, heuristic E5 added (informed by dev data).** In the Transformer D4 dev round, discovered rules used the token immediately after the target value (post_tgt), which none of E1–E4 cover. E5 = {tgt_value, post_tgt} at all layers. It is evaluated on every target in the confirm round and is eligible for source-side E* selection. Because it was chosen after seeing dev seeds, E5 is labelled dev-informed in the report. It makes the heuristic baseline stronger and therefore the test of source-knowledge advantage stricter. The dev-round result files were produced before E5 existed and do not contain it.
- **2026-12-01, freeze-time changes from dev-round review.**
  - *Dev observations (exploratory, seeds 0–2):*
    - All three BDH seeds gave the same discovered rule on D4 and D8 (tgt_value at layers 2–5). SE_A, SE_D and E1 were all ≥ 99.4%, a ceiling.
    - Transformer rules differed across seeds (tgt_value vs post_tgt at layers 2–3). Zero-shot transfer ranged from 2% to 100% depending on the source. Source-initialised calibration (I) reached a given SE with fewer target scenarios than target-only calibration (J).
    - The prefilter check matched exact greedy in 4 of 4 cases.
  - *Report fixes (no change to any measurement):* percent values were scaled ×100 twice, now fixed. Calibration cost was summarised as a count of batched passes, which does not grow with budget below the batch size. It is now reported as estimated FLOPs and rows, and decision rule B is stated in FLOPs.
  - *Ceiling interpretation rule* added to Section 7. It makes no claim easier to reach.
  - *Pearson cell-effect correlation* added as a secondary H1 metric. In the dev round, BDH seeds with identical discovered rules had low Spearman correlations (0.08–0.58), because the ranking is dominated by many near-zero cells. Spearman remains the pre-specified primary metric. Pearson was added after seeing that it is higher for BDH, so it is labelled dev-informed and may not be used as the primary basis of any claim.
