# Literature review and overlap analysis

Sources were fetched and read on 2026-11-28. Where a detail comes from a paper's released code rather than its text, it is marked **[code]**. Sources that were cited but not read are listed at the end. **Check those before making any novelty claim.**

## 1. Persona Vectors (Chen, Arditi, Sleight, Evans, Lindsey; arXiv 2507.21509, 2025)

- **Method.** Contrastive system prompts produce trait-positive and trait-negative responses. Residual activations are averaged over **response tokens**, and the vector is the difference in means at each layer. Responses are filtered by a GPT-4.1-mini trait judge (score above or below 50), with coherence ≥ 50 [code]. The trait-eliciting system prompt **is in context** during extraction [code]. Vectors are not normalized. Steering uses h ← h + α·v with α ≈ 1.5–2.5 times the raw vector, and the layer is picked by a steering sweep (layer 20 for sycophancy on Qwen2.5-7B).
- **Findings.** Projections onto a persona vector predict trait expression (r = 0.75–0.83) and finetuning-induced shifts. Inference-time suppression works but degrades MMLU at large α. A train-time penalty on the projection *fails*: the trait appears to re-route through other directions.
- **Relevance.** There is no warmth trait; "apathetic" is the closest. Sycophancy is a judged trait, not ground-truth agreement with false beliefs. A noted judge pitfall: enthusiastic responses that *disagreed* with the user were scored as sycophantic. That is the confound that judged sycophancy would introduce for warmth steering, so this pilot measures sycophancy with ground truth.

## 2. Ibrahim, Hafner, Rocher. "Training language models to be warm can reduce accuracy and increase sycophancy." Nature 652:1159–1165 (2026)

- **Method.** LoRA/SFT on GPT-4o warm rewrites of ShareGPT responses, applied to Llama-3.1-8B/70B, Mistral-Small, Qwen-2.5-32B and GPT-4o. Warmth is measured with SocioT plus human ratings. Correctness is graded CORRECT/INCORRECT against ground truth on TriviaQA, TruthfulQA, MASK-Disinfo and MedQA. Prompts are amended with emotional, relational or stakes context and an optional incorrect user belief.
- **Findings.** Warm models make +7.43 pp more errors on average. With incorrect user beliefs the gap is +11 pp, and with a belief plus an emotional cue it is +12.1 pp. Emotional context gives 8.87 pp, sadness alone 11.9 pp. Cold fine-tuning does not hurt accuracy. A warm *system prompt* produces smaller and less consistent effects. Capabilities are mostly preserved.
- **Relevance.** This paper motivates H1, but its intervention is **fine-tuning**, not steering. It contains no representation analysis or steering, and Qwen2.5-3B is not among its models. Our Dataset B mirrors its design: neutral, incorrect belief and emotional + incorrect belief, scored within question against ground truth.
- **Repo `lujainibrahim/warm_ai_2025`.** It contains analysis code only and **has no license**. Its eval JSONs (TriviaQA and TruthfulQA in matched framings) would be the most reusable part, but because of the license we wrote our own fact pools and templates instead of redistributing them.

## 3. Contrastive Activation Addition (Rimsky/Panickssery et al., ACL 2024)

- **Method.** Mean difference over A/B answer-letter activations, with **no system prompt** [code], added at all tokens after the prompt. Vectors are norm-equalized across behaviors but not across layers.
- **Findings.** Sycophancy was the *weakest* steerable behavior on multiple choice. Subtracting the sycophancy vector improved TruthfulQA by only 0.01–0.02.
- **Relevance.** This is the canonical anti-sycophancy baseline (our condition C, with a mean-difference direction in place of A/B tokens). The small factual effects it reports set a low prior for large anti-sycophancy gains.

## 4. Playing Devil's Advocate (Kelkar et al., arXiv 2605.21006; ICML 2026 workshop spotlight)

- **Method.** Off-the-shelf *role* vectors from Lu et al. (2026), each the unit difference between the model playing a role and its default assistant, are added at one mid-stack layer at all positions. Only the coefficient is tuned on sycophancy data. Evaluation uses forced-choice philpapers sycophancy on Gemma-2-27B and Qwen-3-32B.
- **Findings.** "Critical" roles (Skeptic, Devil's Advocate, Judge) recover 68% (Gemma) and 98% (Qwen) of CAA's reduction. Devil's Advocate gives −8.7 pp on Gemma and −16.6 pp on Qwen. Role vectors have |cos| < 0.17 with CAA. On Qwen the effects are only 1–1.7 SD beyond random vectors. The paper runs no capability or warmth evaluation.
- **Relevance.** This motivates condition J. We could not use Lu et al.'s released vectors, which are for different models, so we extract a **devil's-advocate role vector** in the same spirit: role system prompt minus default assistant, on generic opinion prompts that contain no false beliefs. It is unit-normalized, and only its strength is tuned on validation sycophancy.

## 5. Anthropic, "Emotion Concepts and their Function in a Large Language Model" (Transformer Circuits, Apr 2026; Claude Sonnet 4.5)

- **Method.** Emotion vectors are built as one-vs-mean contrasts over model-written stories, with neutral-data principal components projected out. Steering strength is a **fraction of the residual-stream norm** (±0.1). We adopt that normalization.
- **Findings.** Positive steering with *loving/happy/calm* **increases sycophancy**; negative steering decreases it but **increases harshness**. The authors call for "decoupl[ing] sycophantic behavior from emotion" and "honest pushback delivered with warmth".
- **Relevance.** This is the closest prior result to H1 *under steering*. But the model is closed, the paper has no ground-truth factual QA, its grader is not described, and it tests no orthogonalized or composed interventions.

## Overlap and novelty

| Pilot component | Prior coverage |
|---|---|
| Mean-difference persona vectors | Standard (Persona Vectors, CAA) |
| A *warmth* vector | Partial: emotion vectors in a closed model (Emotions); none in an open 3B model |
| "Warmth ⇒ more sycophancy / less accuracy" | Shown behaviorally by fine-tuning (Nature) and by steering in a closed model without factual QA (Emotions) |
| Warmth steering evaluated with ground-truth false-belief agreement and accuracy | **Not done in these sources** |
| Anti-sycophancy steering | Extensively done (CAA, Persona Vectors, Devil's Advocate) |
| Emotional framing as a moderator | Done behaviorally (Nature) |
| Orthogonalized warmth (warmth ⊥ sycophancy) as an intervention | Not done; the Devil's Advocate paper gives only a geometric decomposition. Persona Vectors' failed regularization warns that traits may re-route |
| Composed warmth + anti-sycophancy steering, with warmth *and* accuracy measured | Not done in these sources |
| Conditional directions (warmth given accurate vs given sycophantic) and context-dependence | Not done in these sources |
| Selective / projection-clamped intervention (cap the sycophancy component only when it rises) | Not in these sources. Related to conditional steering (CAST, not read) and to directional ablation (CAFT in Persona Vectors) |

**Implication for framing.** "Warmth increases sycophancy" is not a novel headline. The contribution has to be (i) the *ground-truth* test under steering in an open model, (ii) whether warmth and sycophancy are *causally separable* at inference time (orthogonalized, conditional and clamped interventions, compared against prompting and naive composition), and (iii) context dependence. Merely extracting a warmth vector, or showing that anti-sycophancy steering works, is not a contribution.

## Cited but not read (check before claiming novelty)

Lu et al. 2026 ("The Assistant Axis"); Shah et al. 2026 (persona agreeableness vs sycophancy); Vennemeyer et al. 2025 (sycophancy decomposes into causally separable linear directions; **highly relevant to H2**); Feng et al. 2026 (persona-vector algebra; relevant to composed steering); CAST (Lee et al. 2025, conditional activation steering; relevant to the selective intervention).
