_Status: **pilot complete, 3 training seeds per architecture.** Seed 0 ran every intervention condition. Seeds 1–2 ran single-layer whole-layer controls plus all-layer top-k budgets and donor transplants, but no single-layer top-k budgets (so 4.2–4.4 are seed 0 only, and 4.5 uses whole-layer patches for seeds 1–2). These notes interpret the auto-generated tables above. Any number quoted here also appears in a table above. Each seed is a separate training run, evaluated on the same benchmark scenarios._

**Disclosure of post-hoc analysis choices.** The following were added after inspecting seed-0 results, so they are exploratory rather than pre-registered:
1. Donor-transplant conditions (4.4c), because matched counterfactuals make collateral damage ~0 by construction.
2. Top-k budgets for all-layer memory families (4.4b), because single-layer patches cannot fully transfer a BDH memory.
3. Grouping families into native memory, token-aligned KV memory, and write-position activations, and excluding the write-position group from the success criterion, because layer-0 write-position patches approximate input-token substitution.
4. The token-locality breakdown (4.4a).
5. Parsimonious budget selection: the smallest budget within 1 pp of the best validation score.
6. Counting only baselines in a comparable task regime (mean test accuracy within 5 pp of BDH) toward the +10 pp criterion. Linear attention (~75% test accuracy) is excluded; its comparison is still reported as "not counted".
7. Using the donor-transplant comparison (rather than the matched-counterfactual one) for the automatic +10 pp criterion, since only the donor design can register collateral damage. The matched-counterfactual comparison is discussed below.

The seed-1/2 configuration was fixed before any seed-1/2 results were seen.

**Behaviour (Phase 1).**
- BDH and the softmax Transformer both solve the benchmark in all three seeds: 99.5–100% test accuracy, and ≥93% on held-out lengths, task compositions, and unseen key-value pairs.
- Linear attention does not reach a comparable regime in any seed. Its test accuracy is 74.7–75.3%, falling to 37–39% recall at 16 stored pairs, the expected capacity limit of a 64-dim-per-head linear state. Comparisons involving linear attention are reported but not counted.
- BDH reached high accuracy in fewer optimizer steps than the Transformer (4000–4500 vs 5750–6750), but at ~4–5× the estimated training FLOPs. This is not a sample-efficiency claim at matched compute.

**Representations (Phase 3).** These are stable across seeds for BDH.
- BDH's neuron layer is sparse: 4–8% of 8192 units are active at value tokens beyond layer 0. Active units are strongly key-selective in layers 2–5 (mean selectivity 0.84–0.90).
- The softmax Transformer's ReLU MLP is about as sparse in its middle layers (0.6–8% active) and similarly key-selective (0.77–0.91). Sparsity and selectivity alone do not distinguish BDH (relevant to H3).
- In BDH, the key bound to a value becomes linearly decodable at the value token gradually (residual probe ≈ 0.2–0.5 → 0.8–0.9 → 0.95 → 1.0 across layers 0–3), in all seeds. The Transformer differs between seeds. In seeds 0 and 2 the key is decodable at the value token from layer 0 (1.00). In seed 1 it never is (0.36–0.46). Seed 1 learned a solution that does not bind key and value at the value token.

**Causal interventions (Phase 4).**
- *Instrumentation is exact (all seeds).* Sham patches never change behaviour, and the all-layer memory patch reproduces the counterfactual run for every architecture and seed.
- *Targeted memory patches beat random patches* of the same size for every memory family (seed 0, 7/7). Random all-layer patches of the selected sizes have little or no effect in every seed (0–4% edit).
- *Single-layer memory edits are seed-dependent for the Transformer, not for BDH.* The best single whole-layer patch of BDH's synaptic state transfers a memory in 32–38% of test scenarios across seeds. The Transformer's best single-layer KV patch reaches 59%, 70%, and 21% in seeds 0, 1, and 2. So the matched-counterfactual comparison (4.5) gives BDH − Transformer ≈ −28 to −31 pp in seeds 0–1 but **+16 pp (all) / +23 pp (jointly correct) in seed 2**. Layer locality therefore does not robustly favour either architecture. BDH spreads each fact over several layers consistently; the Transformer sometimes concentrates it in one layer and sometimes does not.
- *Within a layer (seed 0 only),* 256 of 8192 BDH state rows (3.1%) reach 90% of the single-layer effect, versus 8 of 60 Transformer KV head×position entries (13%) and 16 of 256 linear-attention rows (6%).
- *All-layer localization is reproducible (4.4b).* In every seed, 256 of 49,152 BDH synaptic-state rows (0.5%; relative norm 0.03–0.04) transfer 94–100% of memories. One token position (the changed write's value token) at all layers transfers 99–100%. The Transformer needs 4–16 of 240 KV head×position entries (1.7–6.7%; norm 0.06–0.16) and 4 positions for ~100%. BDH's footprint is smaller as a fraction and a norm and larger in absolute count. The components differ in kind (a 128-dim state row vs a head×position KV entry), so no single normalisation settles this.
- *Token locality is BDH's most robust distinguishing property (4.4a).* Patching only the changed write's value-token memory at all layers transfers the fact in 100%, 100%, and 99.7% of BDH test scenarios (seeds 0–2), uniformly across write slots. For the Transformer the figure is 85%, 0%, and 80%. In seeds 0 and 2 it fails mainly when the changed write is the most recent one (slot 3: 42% / 22%). In seed 1 it fails everywhere, matching the probe result above. Linear attention is at 8–9%. In BDH, a fact's memory sits at its own write token in every layer and every seed. Whether a Transformer does this depends on the training run.
- *Selectivity under donor transplants (4.4c, H2), replicated in 3 seeds.* Whole-memory donor transplants destroy unrelated memories (≈100% collateral for BDH and the Transformer), so the design can detect collateral damage. At ≤5 pp validation collateral, both architectures make clean edits in every seed:
  - BDH: 97.7–100% edit, 0.0% collateral, 256 state rows ranked by the training-fitted per-key ranking.
  - Transformer: 99.7–100% edit, 0.0% collateral, 4–16 KV entries.
  - On jointly-correct scenarios, BDH − Transformer is −2.5, 0.0, and −1.2 pp (native memory) and 0.0, 0.0, and +1.2 pp (token-aligned KV).
- *Pre-specified +10 pp criterion: not met.* No comparable baseline is beaten by ≥10 pp on memory interventions under donor transplants in any seed. Under matched counterfactuals, BDH beats the Transformer by ≥10 pp only in seed 2, from the Transformer's weak single-layer localization in that seed, and loses by ~30 pp in the other two. That is not a robust effect. Write-position residual patches favour BDH (+20–100 pp) but are excluded, because they approximate input-token substitution. The +100 pp in seed 1 reflects that seed's Transformer not storing the fact at the value token at all.

**Bottom line.** On this benchmark at ~3M parameters, across three seeds, BDH's memory is as editable and as selective as a softmax Transformer's KV cache, but not more so.
- **H2 (more precise edits at matched collateral) is not supported.** Both architectures reach ~100% edit success with ~0 collateral under the donor test.
- **H1 is mixed.** BDH has a smaller fractional and norm-based footprint and an absolutely larger component count, and neither architecture wins robustly on single-layer locality.
- **BDH's clearest advantage is consistency of where memory lives.** In every seed, a fact is stored at its own write token in every layer, and training-fitted per-key rankings of synaptic-state rows transfer to new sequences as well as per-example attribution. The Transformer reaches equally clean edits, but its storage location (which layer; whether at the value token at all) changes from seed to seed. For an interpreter, BDH memory may therefore be more *predictable* to locate, even though it is not more *editable*.

That predictability claim rests on three seeds and one synthetic task, so it is a hypothesis for the full study, not a finding. The defensible paper is an "architectural interpretability evaluation" with a null result on edit precision, plus the seed-stability and token-locality observations.
