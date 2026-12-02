# Phase 2 Viability Round: Analyst Notes

_Written 2026-12-02 after the confirmation round. Every number comes from `reports/phase2/PILOT_REPORT.md` (auto-generated from `results/phase2/pilot`) or from the same result files. The protocol was frozen at commit `30698bb`, before any confirmation model was analysed. Pre-freeze amendments are listed in PROTOCOL Section 10._

## Scope and caveats (read first)

- **Models.** 2 fresh confirmation targets per architecture (seeds 1000, 1001) and 3 development source seeds (0, 1, 2). The statistical unit is the trained model, so every architecture contrast here is a **descriptive effect size over 2 targets, not a significance test**. Confidence intervals in the report are scenario-bootstrap intervals *within* a model and say nothing about seed-to-seed variance.
- **Benchmark.** One synthetic key–value recall benchmark (D4, primary; D8, secondary), with one intervention family (token-aligned memory entries, `kv_pos`). Nothing here speaks to natural language, larger models, or other memory tasks.
- **Dev-informed analyses.** Heuristic **E5** (target value + next token, all layers) and the **Pearson** signature metric were added after seeing dev seeds. They are labelled dev-informed and are not used as the sole basis of any claim below.
- **Novelty.** None of this is a novel *method*. Causal patching, cross-model circuit comparison and token-level localization of associative memory are established (see LITERATURE.md, especially "How Linear Attention Remembers"). The question here is only whether a *specific* localization rule transfers across independently trained seeds, and whether that beats trivial baselines.

## 1. Does the token-locality finding replicate?

**Yes, for BDH. Seed-dependent for the Transformer, as before.** (R1, pre-registered prediction: BDH ≥ 95% on each fresh seed.)

| Seed | BDH | Transformer |
|---|---|---|
| 0 (dev) | 100.0% | 85.0% |
| 1 (dev) | 100.0% | 0.0% |
| 2 (dev) | 99.7% | 79.7% |
| **1000 (confirm)** | **100.0%** [100, 100] | **0.0%** [0, 0] |
| **1001 (confirm)** | **100.0%** [100, 100] | **80.7%** [76, 85] |

- **BDH.** Patching the target value token's memory at every layer transfers the fact on both fresh seeds. All 5 BDH seeds, on both tasks, independently converged on the same minimal rule: `tgt_value` at layers 2–5. Cross-seed rule Jaccard = 1.00 over 10 pairs on D4 and D8, equal to the within-seed bootstrap floor of 1.00.
- **Transformer.** About 1 seed in 3 stores the fact on the token *after* the value (`post_tgt`) rather than on the value token itself. Seed 1000 is such a model. Rule Jaccard is 0.38 (D4) and 0.27 (D8), against within-seed bootstrap floors of 0.82–1.00. So the cross-seed variation is real, not discovery noise.
- **Signatures (H1, primary metric = Spearman of single-cell effects; pairs involving a confirmation model).** BDH 0.51 vs Transformer 0.38 on D4, and BDH 0.54 vs Transformer 0.50 on D8. On the pre-specified primary metric, the architecture difference is small.
  - The dev-informed Pearson metric (BDH 0.96–0.98 vs Transformer 0.31–0.33) and the per-layer state-effect cosine (BDH 0.96–0.97 vs Transformer 0.37–0.41) show a much larger gap.
  - Spearman is low for BDH because most cells have near-zero effect and their ranks are noise. That observation is why Pearson was added, and it is why we do not rest the H1 claim on Pearson.

## 2. Does source knowledge help?

**Not in a way this benchmark can attribute to learned source knowledge.**

Zero-shot transfer of one source seed's rule (regime A) vs full target discovery (D), mean over targets, confirm split:

| | D4 SE_D | D4 SE_A | D4 gap | D8 SE_D | D8 SE_A | D8 gap |
|---|---|---|---|---|---|---|
| BDH | 99.8% | 99.8% | 0.0 pp | 99.8% | 99.8% | 0.0 pp |
| Transformer | 98.0% | 51.0% | 47.0 pp | 95.8% | 39.4% | 56.4 pp |

- **BDH:** a source rule transfers perfectly. That is a ceiling (see Section 3).
- **Transformer:** copying one source seed's rule is unreliable, ranging from 2% to 85% SE depending on the source/target pair. It works only when source and target happen to share the same storage token.
- **Few-shot (regimes I vs J).** For the Transformer, starting from the source rule (I) beats target-only calibration (J) at budget 1 on D4 (79% vs 61% SE). By about 10 calibration scenarios the two are equal. At large budgets, I levels off slightly *below* J (95% vs 97% on D4), apparently because its edits are limited to 4 additions and 2 prunings. Source initialisation buys a small head start, not a lasting advantage.

## 3. Is any advantage explained by trivial heuristics?

**Yes. Every BDH advantage, and more than the Transformer's transfer achieves.**

- **BDH: ceiling.** E1 ("patch the target value token at every layer"), E2, E4 and E5 all reach 99.8%, the same as transfer and full discovery. The pre-registered ceiling rule (PROTOCOL Section 7) applies: SE_D, SE_A and SE_E* are all ≥ 98%. On this benchmark, BDH "transfer" cannot be distinguished from knowing the task structure.
- **Transformer.** The source-selected heuristic E* was E5 for every source.
  - E5 reaches 92% (D4) and 88% (D8), against 51% / 39% for zero-shot transfer: A − E* = −41 pp (D4) and −49 pp (D8). E5 succeeds because it covers *both* storage tokens the Transformer uses.
  - **E5 is dev-informed.** It encodes what three dev Transformers did, so it is "pooled multi-seed knowledge", not a model-free prior. The fair reading is that knowledge from *several* seeds, summarised as a role-level rule, beats one seed's specific rule.
  - Against the pre-specified heuristics alone (E1, the source-side choice under E1–E4), transfer is +10.8 pp on D4 and −4.3 pp on D8. That is mixed and within the variation between two targets.
- **Controls behave as intended (D4, confirm).** Random cells (C, D-ctrl) score ≤ 7%. `scrambled_roles` (right layers, wrong token) scores 0–3%. `scrambled_layers` (right token, random layers) scores 63% for BDH and 16% for the Transformer. So the role carries most of the rule, and layer placement matters on top of it.

## 4. How much target rediscovery is needed?

Budgets to reach 90% of SE_D (D4, confirm; FLOPs are estimated target-adaptation cost):

| Target | Zero-shot A reaches? | I (source-initialised) | J (target-only) |
|---|---|---|---|
| BDH 1000 | yes (0 FLOPs) | 1 scenario, 23 GFLOPs | 25 scenarios, 870 GFLOPs |
| BDH 1001 | yes (0 FLOPs) | 1 scenario, 23 GFLOPs | 10 scenarios, 348 GFLOPs |
| Transformer 1000 | no | 10 scenarios, 36 GFLOPs | 5 scenarios, 28 GFLOPs |
| Transformer 1001 | no | 5 scenarios, 18 GFLOPs | 10 scenarios, 56 GFLOPs |

- **BDH:** no rediscovery is needed at all, but the same is true of the free heuristic E1.
- **Transformer:** 5–10 target scenarios suffice with either I or J, which is cheap in absolute terms (tens of GFLOPs). Full greedy discovery (D) costs about 1,000–1,650 interventions on 200 scenarios.
- **D8:** the pattern is the same. One Transformer target (1001) never reaches 95% of SE_D with I within the 100-scenario grid and needs 500. Its own discovered rule is also the weakest (93% disc SE), so the 95% bar is relative to a lower ceiling.
- **AtP validity**, which I and J rely on, is moderate: Spearman with exact single-cell effects of 0.64–0.85 for BDH and 0.32–0.69 for the Transformer. Few-shot results for low-validity models (Transformer seed 1, 0.32) should be read with that in mind.

## Pre-registered decision rules (PROTOCOL Section 7)

- **Rule A (BDH gap ≥ 10 pp smaller): mechanically MET** (0.0 vs 47.0 pp).
- **Rule B (≤ ½ the FLOPs at 90% SE_D): mechanically MET.** BDH needs 0 FLOPs via zero-shot A; the Transformer's best is 18–28 GFLOPs.
- **Interpretation constraints override both.**
  - The BDH ceiling applies, and E* ≥ A within 2 pp for BDH. Per protocol, this is reported as **"go for the reproducibility / predictable-structure question, not for learned-mechanism transfer."**
  - R1 replicated, so the token-locality claim stands.
- **Net decision.** We do **not** claim that BDH enables cross-model transfer of learned mechanisms.
  - What the data support: on this task, BDH's memory localization is **highly reproducible across seeds (5/5 identical rules) and fully predictable from task structure**.
  - The Transformer's localization varies between at least two storage strategies.
  - That reproducibility contrast is a legitimate finding worth testing at scale, with 2 confirmation targets per architecture as the stated limitation.

## 5. Which experiment would be most decisive?

**Component-level transfer with alignment (regime B / native components), on the 10 existing models, then on a harder task.**

- The token-role level is now exhausted as a test of H2. For BDH, the token × layer rule is fully predictable from task structure, so heuristics cap whatever transfer can show.
- The original hypothesis — that BDH's non-negative, sparse neurons make learned mechanisms transferable — makes a prediction only at the level of individual neurons and state rows, where no task-structure heuristic exists:
  1. Discover the minimal set of BDH state rows / neurons (and Transformer KV heads/dimensions) that carry the fact on each source seed.
  2. Map them to each target with permutation matching (Hungarian on activation correlations) and, as a control, orthogonal Procrustes.
  3. Compare aligned transfer against random-component and unaligned-index controls, and against target-only discovery at matched budgets.
- **Why decisive.** If BDH's aligned neuron-level rules transfer and the Transformer's do not, that is evidence for H2 that no heuristic explains. If neither transfers, the reproducibility seen here is purely token-level, and the "discover once" idea reduces to "know the task".
- **Cost.** No retraining. Discovery over thousands of components is the expensive part and needs a gradient-guided candidate search (AtP, validated against exact patching), as here.
- **Then:** if that comes out positive, scale to ≥ 10 seeds per architecture and to the extended benchmark (overwrites, distractors, 16–32 pairs). That benchmark is where the token-role heuristic is likely to stop working, and the seed count would turn the reproducibility contrast into a testable claim.

## What failed or was changed along the way

- **Greedy prefilter.** Full exact greedy discovery was too slow on the laptop GPU. It was replaced before the freeze by an exact-scored greedy search that prefilters candidates after step 1. Checked against full exact greedy on seed 0 of each architecture and task: 4/4 identical rules.
- **Degenerate control.** The original `scrambled_source` control was the identity for single-role rules (a bug). It was replaced before the freeze by `scrambled_roles` and `scrambled_layers`. The superseded results are kept in `results/phase2/pilot/superseded/`.
- **Report bugs fixed before the freeze.** Percent values were scaled ×100 twice. The calibration cost counted batched passes rather than work done.
- **Overnight pause.** The confirmation round was paused overnight at the user's request (laptop on battery) and resumed from cached stages. No result was recomputed or selected.

## Not executed (planned)

Regime B alignment, native-component transfer, state-only localization, ≥ 10 seeds, repaired linear attention, extended benchmark, architectural ablations, natural-language tasks (PROTOCOL Section 9).
