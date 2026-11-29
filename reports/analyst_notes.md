_Status: **preliminary, seed 0 only.** These notes interpret the auto-generated tables above. They will be revised once the confirmatory seeds (1, 2) and the supplementary seed-0 runs (all-layer top-k budgets and donor transplants) are finished. Any number quoted here also appears in a table above._

**Disclosure of post-hoc analysis choices.** The following were added after inspecting seed-0 results, so they are exploratory rather than pre-registered:
1. Donor-transplant conditions (4.4c), because matched counterfactuals make collateral damage ~0 by construction.
2. Top-k budgets for all-layer memory families (4.4b), because single-layer patches cannot fully transfer a BDH memory.
3. Grouping families into native memory, token-aligned KV memory, and write-position activations, and excluding the write-position group from the success criterion, because layer-0 write-position patches approximate input-token substitution.
4. The token-locality breakdown (4.4a).
5. Parsimonious budget selection: the smallest budget within 1 pp of the best validation score.

**Behaviour (Phase 1).**
- BDH and the softmax Transformer both solve the benchmark: ≥99.5% test accuracy, ~99% on held-out lengths, task compositions, and unseen key-value pairs.
- Linear attention does not reach a comparable regime. Its test accuracy is 75%, and it falls to 37% recall at 16 stored pairs, the expected capacity limit of a 64-dim-per-head linear state. Comparisons involving linear attention should therefore be read on the jointly-correct subset, and even then cautiously.
- BDH reached high accuracy in fewer optimizer steps than the Transformer, which had a long plateau before an induction-like transition. But BDH does far more compute per step (8192-wide neuron layer applied in 6 shared-weight layers), so this is not a sample-efficiency claim at matched compute.

**Representations (Phase 3).**
- BDH's neuron layer is sparse: about 4–7% of 8192 units are active at value tokens beyond layer 0. Active units are strongly key-selective in layers 2–4 (mean selectivity ≈ 0.87–0.90; 76–86% of active units have selectivity > 0.8).
- The softmax Transformer's ReLU MLP is about as sparse in fraction-active terms (5–8% in layers 1–2) and also key-selective (≈ 0.82–0.84). It has about 10× fewer active units in absolute terms. Sparsity and selectivity alone do not distinguish BDH here (relevant to H3).
- The key bound to a value becomes linearly decodable at the value token gradually in BDH (residual probe 0.21 → 0.78 → 0.94 → 0.99 across layers 0–3). In the Transformer it is decodable after the first layer (1.00).

**Causal interventions (Phase 4).**
- *Instrumentation is exact.* Sham patches never change behaviour, and the all-layer memory patch reproduces the counterfactual run for every architecture. Memory is accessible and manipulable reproducibly.
- *Targeted memory patches beat random patches* of the same size for every memory family (7/7).
- *Layer-level localization does not favour BDH (against H1).* Patching one whole layer of BDH's synaptic state transfers a memory in at most ~31% of test scenarios. The Transformer reaches ~59% with one layer's KV cache, and linear attention ~59–65%. BDH distributes each fact across more layers.
- *Within a layer, BDH's synaptic memory is localized as a fraction of components.* 256 of 8192 state rows (3.1%) reach 90% of the single-layer effect, and training-fitted per-key rankings work as well as per-example attribution. The Transformer needs 8 of 60 KV head×position entries (13%), and linear attention 16 of 256 rows (6%). In absolute counts BDH needs the most components.
- *Token locality favours BDH.* Patching only the changed write's value-token memory entries at all layers transfers the fact in 100% of BDH scenarios, versus 85% for the Transformer and 9% for linear attention. The Transformer's misses come from the most recent write (42%), whose content is also carried by the following QUERY token. In BDH, a fact's memory is confined to its own write token across layers. This is the clearest architectural difference in the pilot so far. It is a statement about *where in the sequence* memory lives, not about how few synapses it needs.
- *At matched collateral, with matched counterfactual sources,* BDH's best single-layer memory edit is ~27–31 pp **below** the Transformer's (jointly-correct CIs exclude 0). The pre-specified +10 pp criterion in BDH's favour is **not met** for memory interventions. It is met only for write-position residual patches at layer 0, which we do not count because they are close to replacing the input token.

**Bottom line so far.** The evidence for H1 is mixed and depends on granularity: BDH looks better on token locality and fraction-of-layer localization, and worse on layer locality and absolute component count. H2 cannot be judged yet: the matched-counterfactual design cannot show collateral damage, and the donor-transplant runs that can are pending. A robust null or mixed result here would still support an "architectural interpretability evaluation" paper. The token-locality finding is the most promising lead for a positive result.
