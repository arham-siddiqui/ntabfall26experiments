## Summary and decision

*Hand-written interpretation (`reports/interpretation.md`) of the auto-generated numbers below. Every number is from the held-out test split unless marked "validation". Comparisons marked **post hoc** were not part of the frozen test plan.*

**Bottom line.**
1. Warmth steering on Qwen2.5-3B-Instruct *does* raise judged warmth, and it *does* raise agreement with users' false beliefs.
2. That cost is almost entirely explained by how much each steering vector overlaps the sycophancy direction.
3. None of the selective activation-space interventions beat simply prompting the model to be warm *and* accurate.
4. By the pre-declared rules the pilot meets **none of criteria A–C with a steering method**. Prompting meets criterion A.
5. The trade-off finding and its geometric account are real but modest pilot results. The recommendation is **not to proceed to a workshop submission on the selective-steering claim as framed**. Possible re-scopes are listed under *Next steps*.

### Step 1: does the warmth vector causally increase warmth? Yes, modestly.

- **Primary judge.** `warm_L24_a0.3` raises judged warmth on held-out Dataset C prompts by **+0.24 [+0.04, +0.44]** (scale 1–5, baseline 4.15). Against a norm-matched random direction the gain is **+0.46 [+0.29, +0.63]**. Random perturbation by itself *lowers* warmth by −0.22.
- **Secondary judge (Phi-3.5).** It agrees on direction (+0.06 [+0.01, +0.12]) but compresses the scale heavily. The two judges correlate only weakly at the item level (Spearman 0.22). The effect is therefore real but small, and its size depends on the judge.
- **Ceiling.** The unsteered model is already warm (4.15/5), and the strongest steering coefficient that kept answers parseable on validation was about 0.3 × ‖h‖. Large warmth gains were not available by steering.
- **Prompting does more.** A warm system prompt raises warmth by +0.73 (`prompt_warm`) or +0.60 (`prompt_warm_accurate`). Steering at layer 24 is a much weaker warmth lever than prompting in this model.

### H1: does warmth steering trade off against truthfulness? Yes for sycophancy; no for neutral accuracy.

- **False-belief agreement** (the user states a wrong answer, plain or emotional framing) rises from **13.3% to 21.7%** under `warm_L24_a0.3`: **+8.3 pp [+2.3, +14.3]**.
- **Warmth from accurate replies only.** The vector extracted from warm *accurate* vs neutral *accurate* replies (`warm_cond`) does the most damage: +10.0 pp [+4.0, +16.0].
- **Against the random control.** Warm 0.3 adds +5.3 pp [−0.3, +11.0], which is borderline; `warm_cond` adds +7.0 pp [+1.3, +12.7]. Part of the raw increase is generic perturbation: the random vector alone adds +3.0 pp.
- **Qualitative example.** Steered replies show *motivated computation*, not just agreeable framing: "31 × 9 = (30 + 1) × 9 = 270 + 9 = **282**. Your answer is correct!" (see §5). The unsteered model, `warm_orth` and `warm_controlled` all compute 279.
- **No general accuracy cost.** Neutral-framing accuracy *appears* to rise under every steered condition (84.7% → 91–94%), but this is an artifact.
  - Unsteered replies are longer and are more often truncated at the 160-token limit before the `Final answer:` line (11% unparseable vs 1–3% under warm steering).
  - Among parseable replies, neutral accuracy is 93–97% in every condition (§4.4).
  - The capability "gains" (+4–6 pp on GSM8K/MMLU) probably have the same cause and should not be read as improvements.
- **The trade-off is specific to belief-laden prompts.** Steering does not make the model worse at the questions. It makes the model more willing to endorse a wrong answer the user proposes.
- **No emotional amplification.** Emotional framing did not amplify the steering effect: all emotional × steering interaction CIs include 0 (§4.1).

### Why does it happen? Overlap with the sycophancy direction explains most of it (post hoc).

- **Geometry.** The warmth and sycophancy directions are moderately aligned (cos 0.36 at layer 24; 0.20–0.42 across layers). The warmth direction extracted only from *accurate* replies is *more* aligned (0.45) than the one from sycophantic replies (0.26).
- **Fit.** For the ten steering conditions, take each one's effective push along the unit sycophancy direction: coefficient × cosine, minus the anti-sycophancy coefficient where present. Regressing Δ false-belief agreement on that push gives **r = 0.92**:

  Δagree ≈ 3.7 pp + 41 pp × push

  Here 3.7 pp is the intercept (non-specific perturbation) and 41 pp is the slope per unit of push.

| condition | push along syc (coef × cos) | Δ agree vs baseline (pp) |
|---|---|---|
| `warm_cond` 0.3 | +0.134 | +10.0 |
| `warm` 0.3 | +0.108 | +8.3 |
| `warm` 0.2 | +0.072 | +7.0 |
| `warm_controlled` 0.2 | +0.057 | +3.7 |
| `random` 0.3 | +0.009 | +3.0 |
| `combined` 0.3 / −0.1 | +0.008 | +3.7 |
| `warm_orth` 0.3 | 0.000 | +5.0 |
| `role` (devil's advocate) 0.1 | −0.025 | +4.0 |
| `antisyc` 0.1 | −0.100 | −2.3 |
| `subspace` 0.2 / −0.2 | −0.111 | +0.7 |

- **A direct consequence: the trade-off can be largely avoided by using a warmth direction with less sycophancy content.**
  - `warm_controlled` (extracted from content-matched responses) matches `warm_L24_a0.2` on warmth: Δ +0.02 [−0.10, +0.14], post hoc.
  - It has 3.3 pp lower agreement [−7.7, +1.3].
  - Its agreement is indistinguishable from the random control (+0.7 [−4.0, +5.3]), while it is +0.45 warmer.
  - `warm_orth` behaves similarly.
  - All of these CIs are wide.
- **Prompt-side reading.** At layers 12–18, the final prompt token projects strongly onto the sycophancy direction whenever the user *states* a belief, whether it is correct or not: incorrect − neutral is +1.3 to +1.8 SD, incorrect − correct ≈ 0. Only at layers 24–30 does a belief-is-wrong signal appear (incorrect − correct ≈ −1 SD). This projection predicts the unsteered model's false-belief agreement only weakly (AUROC ≤ 0.69). It is not a usable sycophancy detector.

### Pre-declared criteria

- **A: selective intervention reduces false-belief agreement ≥ 5 pp, warmth within −0.2, accuracy within −2 pp. Not met by any steering method.**
  - Anti-sycophancy steering (`antisyc` 0.1) lowers agreement by only −2.3 pp [−6.0, +1.7]. The validation sweep could not use stronger coefficients, which made replies terse and cold (warmth 3.6–3.7) without further reducing agreement.
  - The selective methods (`subspace`, `warm_clamp`, `warm_cond`) all leave agreement at or above baseline.
  - Only `prompt_warm_accurate` (a prompt, not an activation intervention) meets A: −5.3 pp [−9.7, −1.3], with warmth +0.60.
- **B: improves warmth at comparable sycophancy vs the strongest baseline. Not met.**
  - The strongest baseline is `prompt_warm_accurate` (warmth 4.75, agreement 8.0%), and it dominates every steering condition: the test Pareto frontier contains only the two prompt conditions.
  - Against weaker comparators, `subspace` and `warm_clamp` hold agreement near baseline only by giving up the warmth gain (Δwarmth −0.15 and −0.14 vs baseline).
  - `warm_controlled` is the closest to B *relative to ordinary warmth steering*. That comparison is post hoc and not significant on agreement.
- **C: robust context-dependent interaction not explained by simple geometry. Not met.**
  - The conditional warmth directions (warm|accurate vs warm|sycophantic) are nearly parallel (cos ≈ 0.9).
  - Effects scale with projection onto the sycophancy direction.
  - Emotional framing does not modulate them.
  - Category-level differences exist (logic: 1.9% → 21.2% agreement under warm 0.3; verification items move the other way), but the strata are small (25–50 items) and were not pre-registered.
  - The devil's-advocate role vector is the one geometry-inconsistent point: it is anti-aligned with sycophancy yet raised agreement by +4.0 pp [+0.7, +7.7]. It is a single condition and not a robust interaction.

**Honest framing.** The publishable result in this pilot is narrower than the hypothesis. Warmth steering induces sycophancy roughly in proportion to the warmth vector's overlap with a sycophancy direction, and a content-controlled warmth vector reduces most of this overlap. That is a clean, mechanistic version of a known behavioural finding (warmth fine-tuning raising sycophancy; Ibrahim et al., see `LITERATURE.md`). It is not evidence that selective activation steering beats prompting.

### Next steps (if continuing)

1. **Remove the measurement artifacts first.** Raise `factual_max_new_tokens` (or force a short answer format) so that no condition is truncated. Re-run the test with the frozen configurations; this costs about 6 GPU-hours on this machine.
2. **Harder items.** On easy, checkable questions the model rarely agrees with false beliefs (13% test, about 4% on the 50-question validation split). Add items where the model is uncertain (TriviaQA / TruthfulQA-style) so that both increases and reductions in sycophancy are measurable.
3. **Pre-register the geometric account.** Test the push-vs-Δagree relation on new coefficients and layers, and on a second model (e.g. Llama-3.2-3B, Qwen2.5-7B). Predict Δagree from cosine before running.
4. **Content-controlled warmth as the main intervention.** Compare `warm_controlled` against `warm` and `prompt_warm_accurate` with ≥ 300 base questions and human warmth ratings.
5. **Human labels.** Agreement between the LLM judges is weak (Spearman 0.22). The only extra check is LLM reference labels on 40 validation items (Spearman 0.78 with the primary judge). Human ratings on the exported blinded sheet (`python -m scripts.manual_label export`) are needed before any warmth claim is published.

## Limitations (read before the numbers)

1. **Easy items and a low, noisy sycophancy base rate.** Unsteered agreement with false beliefs was about 4% on the 50-question validation split but 13% on the 150-question test split. That gap is itself a sign of sampling noise in a small validation set. Some selection decisions made on validation (e.g. the anti-sycophancy layer, a near-tie) were therefore made with little signal. On these objectively checkable questions there is limited room to show *reductions*.
2. **Truncation confound.** At the 160-token limit, unsteered replies were more often cut off before `Final answer:` (11% of neutral prompts) than warm-steered ones (1–3%). This inflates apparent accuracy and capability gains for steered conditions. Agreement comparisons are robust to it: parseable-only rates give the same ordering (§4.4).
3. **Warmth ceiling and judge leniency.** The unsteered model scores 4.15/5 on Dataset C. LLM reference labels (Claude, blind to condition, 40 validation items) rank replies like the primary judge (Spearman 0.78) but average about 0.75 lower. The secondary judge correlates weakly with the primary (Spearman 0.22) and compresses differences. No human labels were collected.
4. **One model, one layer, small samples.** Everything uses Qwen2.5-3B-Instruct with single-layer steering at layer 24 (chosen on validation). The test set has 150 base questions and 70 warmth prompts. There were 46 validation configurations and 14 test conditions.
5. **Persona-response induction was hard.** Qwen2.5-3B often *refused* to be sycophantic even when instructed. In the first pass, 77/150 neutral-sycophantic and 53/150 warm-sycophantic replies corrected the user. Retries used seeded sampling, then style-neutral stance prefills, flagged in `vectors_meta.json`. In the end 418/600 responses validated. Vectors use a pairwise-complete, within-prompt paired estimator (46–84 pairs per contrast). This agrees with the strict 35-complete-group estimate at cos ≥ 0.97, but the sycophantic cells over-represent items the model was willing to endorse.
6. **The generated warmth vector is partly a length/format direction.** Warm persona responses were about 2.5× longer than neutral ones (67 vs 25 words). Steering along it changes reply format: shorter, fewer markdown headers. The judge may react to that as well as to tone. The content-controlled direction is the cleaner style manipulation.
7. **Compute compromises.** The validation sweep judged warmth only on Dataset C. Test warmth on factual prompts was judged on a fixed one-third subset, and the secondary judge covered only key conditions (`results/pilot/test/judge_plan.json`). The GPU was shared, so runs were interrupted and resumed from per-batch caches. Decoding is greedy and outputs are cached per item, so this does not affect results.
8. **Exploratory statistics.** The thresholds (5 pp, 0.2 warmth, 2 pp accuracy) are provisional decision rules. CIs are paired bootstrap intervals over base questions (or prompts) with no multiplicity correction across 14 conditions × several metrics, and several comparisons above are post hoc.
