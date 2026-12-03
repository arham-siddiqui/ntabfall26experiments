# Phase 2 Literature Review: Architectural Inductive Bias and Cross-Seed Transfer of Causal Memory Localization

Date of review: 2026-12-01. Scope: the 13 sources the project lead supplied. Every source resolved to the expected paper, and full text was obtained for all 13 (arXiv PDFs, PMLR PDFs via the proceedings pages' GitHub-hosted PDF links, and the SPAR report PDF linked from the library page). For the longer papers I read the abstract, introduction, methods and main results in full, and searched the appendices for seeds, cost accounting and ablation details. I did not read every appendix table. Where a claim comes from a targeted search and not a full read, the section says so.

Terminology used below: a **training seed** is an independently initialised and trained model. Several papers use "seed" for something else, such as pruning-mask seeds, certification-subsampling seeds or clustering seeds. I flag those cases, because they do not measure cross-model mechanism variability.

---

## 1. The Dragon Hatchling (arXiv 2509.26507)

**Status:** Verified, full text (62 pp.; architecture and empirical-findings sections read, rest searched). Actual title: *"The Dragon Hatchling: The Missing Link between the Transformer and Models of the Brain"* (Kosowski, Uznański, Chorowski, Stamirowska, Bartoszkiewicz; Sep 2025).

**Research question.** Can a biologically motivated, scale-free graph model of locally interacting neurons (BDH), and its tensor form BDH-GPU, match Transformer performance while making both neurons and state interpretable?

**Methodology.** BDH-GPU has n neurons and a low-rank dimension d. Parameters are three n×d matrices (E, Dx, Dy). "As in the Universal Transformer... all layers use the same set of weights." Each layer keeps a separate recurrent linear-attention state of size n×d that is updated by rank-1 key×value writes. Activations are ReLU-positive and sparse (about 5% in y). The authors report GPT-2-like scaling from 10M to 1B parameters on language and translation tasks. Interpretability evidence includes: an emergent heavy-tailed, modular neuron graph read from the weights; "monosemantic synapses" (for example a "currency synapse" found on Europarl, Mann–Whitney p < 1e-14); and sparser activation on predictable input. One experiment repeats a parameter-distribution and modularity analysis across **5 independently pretrained seeds**, and finds that 12 of 16 parameter sub-matrices follow the stated prior in all five.

**Closest overlap.** This paper defines our architecture and makes the interpretability-by-design claim we are testing causally.

**Baselines needed.** Our ablations should map onto the paper's architectural levers: shared weights across layers, ReLU positivity and sparsity, the n versus d state size, and neuron-aligned state. We should also report activation sparsity per seed, so that sparsity can be tested as a predictor of transfer.

**What remains different.** The paper's interpretability evidence is correlational and comes from a single model: probing for synapses and inspecting graph structure. Its only cross-seed check covers weight statistics, not causal mechanisms. It runs no interventions, no edit or collateral tests, no cross-model transfer, and no cost accounting.

---

## 2. A Toy Model of Universality (arXiv 2302.03025)

**Status:** Verified, full text (main sections read). Actual title: *"A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations"* (Chughtai, Chan, Nanda; ICML 2023).

**Research question.** Do networks trained on the same task learn the same circuits and features (the universality hypothesis)?

**Methodology.** One-hidden-layer MLPs and one-layer Transformers were trained on composition in seven finite groups (C113, C118, D59, D61, S5, S6, A5), four seeds each, plus 50 seeds for the S5 MLP. The authors reverse-engineer the models through logits and weights in terms of group representations (the "group composition via representations" algorithm). They verify the account with ablations and progress measures (restricted and excluded loss).

**Closest overlap.** This paper is the canonical cross-seed variability study, and it makes the distinction we rely on. Weak universality holds: the *family* of algorithms is shared. Strong universality fails: which representations are learned, and in what order, "is not consistent across different hyperparameters or random seeds."

**Baselines needed.** Our cross-seed reproducibility analysis should report whether BDH and Transformer seeds share the *mechanism class* (write-token storage) separately from whether they share *specific components*, following the weak/strong split. The 50-seed S5 run also sets the standard for seed counts. Our 3 seeds per architecture fall far short of it.

**What remains different.** This paper studies algorithmic tasks, not memory tasks. It does not try to *transfer* a localization procedure. It does not ask whether an architectural constraint narrows the set of solutions, and it does not account for discovery cost. Our question (does architecture shrink the "strong universality" gap enough to cut target-side discovery?) extends their framing but is not answered by it.

---

## 3. Mechanistic Evaluation of Transformers and State Space Models (arXiv 2505.15105)

**Status:** Verified, full text (sections 1–5 read). Actual title: *"Mechanistic evaluation of Transformers and state space models"* (Arora, Rathi, Roashan Selvam, Csordás, Jurafsky, Potts; v3 Jan 2026).

**Research question.** Do architectures with similar Associative Recall (AR) accuracy solve the task with the same mechanism?

**Methodology.** Small models were trained from scratch with the zoology and fla implementations: Attention, BaseConv, Based, DeltaNet, H3, Hyena and Mamba. The authors sweep model dimension (16–256) and learning rate, training about 200 models per experiment. The method is interchange interventions (pyvene): corrupt the key, then restore representations at the key, value or query position and at different components. Restoration at the value token indicates induction; restoration at the query token indicates direct retrieval. Metrics are restored likelihood and accuracy. They also introduce Associative Treecall (a PCFG-based task) and run short-convolution ablations. They report the LR-tuned checkpoint for each configuration. I found no multi-seed analysis: a search for "seed" in the text returned no hits.

**Closest overlap.** This is very close to our pilot's position-wise localization. It uses synthetic AR, counterfactual restoration at key, value and query positions, and compares architectures, including a linear-attention-family model (DeltaNet).

**Baselines needed.** Our locality metric should use their key/value/query restoration protocol, so that our "write-token" result maps onto their induction versus direct-retrieval distinction. We should test explicitly whether the Transformer seeds that did not localize at the write token (seed 2: 0%) use direct retrieval at the query. We should also consider a short-convolution or gating ablation, since they show such components decide which mechanism is learned.

**What remains different.** They compare mechanisms *between* architectures, one tuned checkpoint per configuration. They do not measure *within-architecture* seed variability, transfer localization procedures across seeds, or count discovery cost. BDH is not among their models.

---

## 4. Quantifying LLM Attention-Head Stability (arXiv 2602.16740)

**Status:** Verified, full text (methods and results read). Actual title: *"Quantifying LLM Attention-Head Stability: Implications for Circuit Universality"* (Bali, Stanley, Suresh, Bzdok; Feb 2026).

**Research question.** Are attention heads reproducible across independently initialised refits of the same architecture?

**Methodology.** GPT-like decoder-only models in 26 configurations: depth 2, 4 or 8; 8 or 16 heads; MLP or attention-only variants; Adam or AdamW; plus GPT-2-small. They trained **50 refits** for each 2-, 4- and 8-layer configuration and 5 refits for GPT-2-small, on a C4 subset or OpenWebText. The stability metric is cosine similarity of flattened post-softmax attention matrices over 100 prompts, using best-match (max) within the same layer and averaging over refits. This needs no Hungarian matching. There is also a cross-layer variant. Residual-stream stability is measured with RBF-kernel CKA. Functional importance is the change in perplexity after zero-ablating a head. Findings: middle layers are the least stable; instability grows with depth; unstable later-layer heads matter more; AdamW weight decay substantially improves stability; the residual stream is more stable than individual heads.

**Closest overlap.** This is a direct measurement of cross-seed component variability within an architecture, which is the precondition for our transfer question.

**Baselines needed.** For Transformer seeds, compute their per-head stability score S_h and test whether it predicts zero-shot transfer success. Report CKA between seeds for each architecture. Training configuration has to be controlled: weight decay alone changes stability, so BDH and the Transformers must be trained with matched optimiser and weight decay, or weight decay must be ablated. Otherwise an "architecture effect" may just be a regularisation effect.

**What remains different.** Their metric is representational and observational (attention patterns), and their only functional measure is ablation perplexity. They run no causal memory localization, no transfer procedure, no non-Transformer architecture and no cost accounting.

---

## 5. Differentiable Faithfulness Alignment for Cross-Model Circuit Transfer (arXiv 2604.24302)

**Status:** Verified, full text (main paper and Appendix C/D read). Actual title matches; Shao, Wang, Cohen, Korhonen, Belinkov; COLM 2026 (v2 Nov 2026).

**Research question.** Can node-importance scores from a small source model predict a faithful circuit in a larger target model without full target-side discovery?

**Methodology.** The source models are Llama-3 1B/3B/8B and Qwen-2.5 0.5B/1.5B/3B, on the six MIB tasks: IOI, MCQA, arithmetic +/−, ARC-E and ARC-C. Nodes are attention heads and MLPs. Source scores come from node attribution patching (NAP, NAP-IG variants). A linear map W (|V_S|×|V_L|) projects source scores to target scores. These pass through a sigmoid to form a soft mask that interpolates clean and corrupted target activations. W is trained with KL faithfulness plus an L1 penalty. The metric is CPR, the area under faithfulness versus top-k fraction, following MIB. There are three regimes: in-distribution, near-distribution and leave-one-task-out zero-shot. Controls are random W, scrambled source scores, permuted W columns, and a **heuristic depth-mapped W** (architecture-only prior). The best result is Llama 1B→3B (MCQA recovery 103% of direct attribution). Transfer is weaker for larger gaps and for Qwen. The paper states its regimes "are not matched-budget comparisons". Appendix C says target computation is "amortized rather than one-shot", but gives no counts.

**Closest overlap.** This is the strongest overlap with our regimes A–C and E. It is explicit cross-model circuit transfer that avoids target-side discovery, and it includes an architecture-only heuristic baseline.

**Baselines needed.** Implement a DFA-style learned score alignment as a regime-C competitor. Reuse their four controls; their heuristic W corresponds to our regime E. Report CPR-style faithfulness-versus-budget curves.

**What remains different.** DFA transfers across *scale within a family*, not across training seeds at fixed architecture. It does not vary architecture to test whether inductive bias changes transferability. It does not compare transfer to target-only discovery at matched budget. It gives no explicit cost accounting, and it does not use synthetic memory or editing. Cross-model circuit transfer itself is clearly prior work.

---

## 6. Weight-Sparse Transformers Have Interpretable Circuits (PMLR v306, gao26w)

**Status:** Verified, full text (methods and main results read; PDF from the proceedings page link). Actual title: *"Weight-sparse transformers have interpretable circuits"* (Gao, Rajaram, Coxon, Govande, Baker, Mossing; ICML 2026).

**Research question.** Does training with most weights fixed at zero yield small, human-understandable task circuits?

**Methodology.** GPT-2-style Transformers were trained on Python code with an L0 constraint on all weights: top-magnitude projection after each AdamW step, annealed to as few as about 1 in 1000 nonzero weights, plus mild activation sparsity. The authors built 20 hand-made binary next-token tasks (quote closing, bracket depth, variable type). They prune with learned binary node masks (straight-through estimator) toward a target task loss of 0.15, with mean ablation. Nodes are individual neurons, attention channels and residual reads and writes. The metric is circuit size (edges) at matched loss. They find sparse-model circuits about 16× smaller than dense circuits at equal pretraining loss, and they verify necessity and sufficiency. "Bridges" couple sparse models to dense models. Seed-level analysis is limited to per-token loss correlation between dense seeds (0.94).

**Closest overlap.** The paper shows that an architectural or training constraint (weight sparsity) makes circuits more localizable. That is the same type of claim we make for BDH's activation sparsity and tied structure.

**Baselines needed.** Include circuit size at matched faithfulness for each architecture, since it is a standard "localizability" measure, and use mean ablation as an alternative intervention. If feasible, add a weight-sparse Transformer arm to separate *weight* sparsity from BDH's *activation* sparsity.

**What remains different.** The paper studies circuit compactness within one model, not reproducibility or transfer across seeds. It uses code tasks, not KV memory, and does no discovery-cost accounting. BDH's sparsity is architectural (positive activations), not a weight-L0 constraint.

---

## 7. How Linear Attention Remembers (arXiv 2609.33093)

**Status:** Verified, full text (sections 1–4.1 read; memory-load section summarised from abstract and a skim). Actual title matches; Lee, Park, Kim, Ko; Sep 2026.

**Research question.** How do fixed-size recurrent states in linear attention write, retain and read individual facts?

**Methodology.** Pretrained GLA-340M, GDN-340M, GDN-1.3B, a near-matched hybrid GDN-340M, and hybrid Qwen3.5-4B/9B, with no fine-tuning. The task is controlled associative recall embedded in WikiText-103 context, scored as four-choice accuracy plus logit margin. Methods use recipient/donor pairs: a head screen by donor-state swap on a development split (heads are then frozen); fact-time **write block** and **donor write** (donor value wins in 68–90% of cases, with norm-matched random and control-head baselines); pre-query **state swap**; query-time **output patch** and **output restore**; and a four-fact edit giving 61–89% target transfer and 0.4–1.4% non-target breaks. Cross-fact coupling is tested by decomposing state differences into parallel and orthogonal parts. The paper also varies memory load and context length, and runs hybrid substrate swaps (recall shifts to the full-attention KV cache). Uncertainty is a source-level bootstrap. Each architecture is a single released checkpoint, and the paper notes that the hybrid pair need not share a seed.

**Closest overlap.** Near-identical *pilot-level* methodology: write/state/read localization in linear-attention memory, donor patching, and edit success versus collateral on other keys.

**Baselines needed.** Adopt their full intervention set (write block, donor write, state swap, output patch and restore) and their controls (norm-matched random, control head). Add their non-additivity test (joint versus summed effects). Report memory-load curves for each architecture.

**What remains different.** One checkpoint per architecture: no seed variability, no transfer of the discovered head or protocol to new models, no cost accounting, and no BDH. Our pilot results on write/state/read memory are **not novel relative to this paper**. Only the cross-seed transfer question is.

---

## 8. Architecture, Not Scale (arXiv 2605.08853)

**Status:** Verified, full text. Actual title: *"Architecture, Not Scale: Circuit Localization in Large Language Models"* (Venkatesh; May 2026).

**Research question.** Is circuit localizability decided more by architecture (GQA versus MHA) than by model size?

**Methodology.** Pythia 160M/1.4B/6.9B (MHA) against Qwen2.5 0.5B/1.5B/7B (GQA), using TransformerLens. Tasks are IOI (fahamu/ioi, 500 sentences), induction on random repeated tokens, and 493 single-token factual-recall facts under per-model and shared-fact conditions. The method is head ablation. Metrics are top-head score and "heads-to-80%" greedy ablations. A random mid-layer head serves as a negative control. Findings: GQA circuits concentrate in 1–6 heads, while MHA needs 2–135 ablations. Qwen factual recall moves to layer 0 above 0.5B ("phase transition"). In this paper, "stability" means stability across input-difficulty conditions, not across seeds.

**Closest overlap.** This paper makes our headline framing: architecture predicts how concentrated and stable localization is.

**Baselines needed.** Report a heads-to-80% (components-to-X%-damage) concentration metric for each architecture and seed. We must also avoid its main confound. Pythia and Qwen differ in data, tokenizer, training recipe and much else besides GQA. Our controlled training at matched parameters, data and optimiser is the corrective, and we should say so.

**What remains different.** One model per size; no seed replication, no transfer, no cost accounting; families confounded. The claim "architecture affects circuit localizability" is **already made here**, so we cannot claim it as novel.

---

## 9. Polymorphism Is Rotation (arXiv 2605.24577)

**Status:** Verified, full text (sections 1–8 read). Actual title: *"Polymorphism Is Rotation: Operational Mechanistic Interpretability from a Two-Layer Transformer to Pythia-70m"* (McCann; May 2026).

**Research question.** Why do independently trained models look universal by SAE decoder cosine yet fail to share SAEs, and can a simple alignment fix this?

**Methodology.** A 104k-parameter two-layer Transformer on bounded-depth Dyck-3, in two cohorts: seeds 0–4 with shared frozen I/O and seeds 100–104 independently initialised. Also nine public Pythia-70m seeds. There are pre-registered "bars": behavioural KL, weight MSE under symmetry alignment, and predicted-versus-measured patch and ablation effects. For seed pairs, an orthogonal Procrustes fit on one batch of activations is followed by a cross-seed SAE explained-variance test (EV is negative naively and within 0.025 of the within-seed ceiling after rotation). A Haar test on R and steering-vector transfer (clean, partial or inverted regimes) complete the set. Key causal results: after symmetry alignment, **cross-seed component-effect prediction reaches only r = 0.52–0.69**. **Attribution patching anti-correlates with measured patch effects at convergence** (r from −0.63 to +0.59 over 5 seeds; Pythia r = 0.05), while integrated gradients gives r > 0.999.

**Closest overlap.** This paper covers our regime B directly: cross-seed transfer through unsupervised Procrustes alignment, with causal-effect prediction across seeds.

**Baselines needed.** Use single-batch orthogonal Procrustes as the default regime-B baseline, alongside permutation (Hungarian) matching. Report cross-seed Pearson r between source-predicted and target-measured component effects. Validate our attribution-patching (AP) top-k budgets against exact patching or integrated gradients for each architecture. Our pilot used AP, and this paper shows AP can fail near convergence.

**What remains different.** It studies only Transformers, on Dyck and language modelling rather than KV memory editing. It does not ask whether architecture narrows the rotation or permutation freedom. That is a sharp hypothesis for BDH: ReLU-positive neuron coordinates break rotation symmetry and leave only permutation. It has no matched-budget discovery comparison and no cost accounting.

---

## 10. From Circuit Evidence to Mechanistic Theory (arXiv 2605.21303)

**Status:** Verified, full text (sections 1–3.8 and Appendix H.6 read). Actual title: *"From Circuit Evidence to Mechanistic Theory: An Inductive Logic Approach"* (Aljaafari, Carvalho, Freitas; May 2026).

**Research question.** Can circuit findings be stated formally so they can be compared, refined and transferred across models?

**Methodology.** Circuits were found with EAP-IG (k = 200 edges) for 5 tasks (Location, Time, Path, IOI, Greater-Than) in Pythia-14M, Pythia-1B and Llama-3.2-1B, in a scaled version with 10 tasks × 3 prompt splits per model. Each circuit gets a Causal Functional Signature (component causal scores and token-role profiles) and an ILP-learned architectural signature (Horn clauses over scale-invariant predicates), compared by θ-subsumption. Baselines are graph-kernel (WL) and feature-vector representations. Transfer runs **retrieval plus validation**: the system searches a *registry of circuits already discovered in the target*, then applies behavioural and causal thresholds, falling back to full discovery if nothing passes (Pythia-14M→1B and Llama→Pythia-1B; all 5 tasks accepted).

**Closest overlap.** The paper defines cross-model "signatures" of mechanisms, which resemble our write/state/read causal signatures.

**Baselines needed.** Optionally encode our locality signatures in a similar abstract predicate form (for example "stores at write token, all layers") so that architecture-level claims can be compared formally. Their within-task versus between-task structural variance (WL distance) is a useful reproducibility diagnostic.

**What remains different.** Their transfer *needs target-side circuit discovery* to fill the registry, so it does not reduce rediscovery cost. Variation is across scale and family, not seeds. There are no memory tasks and no cost accounting.

---

## 11. Certified Circuits (PMLR v306, anani26a)

**Status:** Verified, full text (sections 1–2 and Appendix F.2 read; PDF from the proceedings page link). Actual title: *"Certified Circuits: Stability Guarantees for Mechanistic Circuits"* (Anani, Lorenz, Schiele, Fritz, Fischer; ICML 2026).

**Research question.** Can circuit discovery be made provably stable to bounded changes in the concept dataset?

**Methodology.** An algorithm-agnostic wrapper repeatedly subsamples the concept dataset, runs any base discovery method, and keeps components whose inclusion vote is certified invariant under edit distance r. Components that cannot be certified are dropped ("adaptive sparsity"). Models are ResNet-50/101 and ViT-B/16 (ImageNet plus four OOD sets, with neuron top-K scoring) and GPT-2 small (IOI, IOI-Hard, Greater-Than, with EAP-IG edges). The paper reports up to 56% higher OOD accuracy and up to 80% fewer edges. App. F.2 runs the *certification pipeline* 40 times with independent seeds and reports pairwise IoU. These seeds are subsampling seeds on a fixed trained model, not training seeds.

**Closest overlap.** The paper deals with the stability of discovered circuits and generalisation out of distribution.

**Baselines needed.** As a robustness check on the *source-side* localization, compare transferring a certified (subsample-voted) component set against a raw top-k set. A stable source circuit should transfer better. Report the IoU of top-k sets under data subsampling within each seed.

**What remains different.** It certifies stability to dataset perturbation for one model. It does not address variation across independently trained models, architectural bias or cost. Certification itself multiplies discovery cost (n = 1,000 deletion masks in F.2), which is relevant to our cost accounting.

---

## 12. Mechanistic Interpretability as Statistical Estimation (PMLR v306, meloux26a)

**Status:** Verified, full text (sections 1–4 and 6 read; PDF from the proceedings page link). Actual title: *"Mechanistic Interpretability as Statistical Estimation: A Variance Analysis"* (Méloux, Portet, Peyrard; ICML 2026).

**Research question.** How variable are causal mediation scores and the circuits built from them?

**Methodology.** GPT-2 small, Llama-3.2-1B and Llama-3.2-1B-Instruct on IOI, subject-verb agreement and Greater-Than (Hanna et al. setup). Methods are exact CMA (single-edge patching), EAP, EAP-IG-inputs and EAP-IG-activations. Perturbations are bootstrap resampling (n = 100), distribution shift and re-prompting, Gaussian-noise counterfactuals of varying strength, and methodological choices (aggregation, intervention type, pruning). Metrics are pairwise Jaccard of edge sets, circuit error, KL, and coefficient of variation. Findings: exact single-input CMA scores are already high-variance, EAP adds noise, and circuits are unstable along nearly every axis. The paper recommends always reporting bootstrap stability, and tentatively suggests mean pairwise Jaccard ≥ 0.8 (n ≥ 100) as the minimum bar for calling a circuit "stable".

**Closest overlap.** This paper is the methodological basis for separating estimator variance from real cross-seed mechanism variance.

**Baselines needed.** For each model, report within-seed bootstrap Jaccard of the discovered component set (n ≥ 100) and the CV of edit success, and compare cross-seed overlap against that ceiling. A target-seed "transfer failure" smaller than the within-seed bootstrap noise is not evidence of mechanistic diversity. Also sweep the counterfactual type (donor prefix versus value substitution versus noise), as they recommend.

**What remains different.** No training-seed variation, architecture comparison, transfer or memory tasks. Their framework is a prerequisite for our analysis, not a competing study.

---

## 13. Exhausting Backup Circuits (SPAR library report)

**Status:** Verified, full text (9-page PDF linked from the library page, read in full). Actual title: *"Exhausting Backup Circuits: Redundancy, Universality, and Necessity in Dense and Weight-Sparse Transformer Circuits"* (Hao; mentor Goldstein; SPAR Spring 2026 working report, dated 2026-07-08 on the page).

**Research question.** How many redundant backup circuits implement a task, and are weight-sparse circuits more "universal"?

**Methodology.** Two released checkpoints from Gao et al.: a dense 2-layer model (d = 128; 2,816 nodes) and a weight-sparse bridge model (d = 1024; 1.56% nonzero; 22,528 nodes), both trained on SimpleStories. The task is pronoun-gender completion, with tense and article as unrelated controls. Discovery uses mask-based pruning under zero ablation (target CE 0.15). An **exhaustion loop** repeats pruning **100 times with 100 random seeds** each round, excludes the most frequent node, and re-prunes until 0/100 succeed. The report also uses held-out-name generalisation (5 folds), selectivity against matched random ablation (z-scores), an "avalanche" probabilistic model (log-correlation 0.98), and NMF atom decomposition with atom-peeling. Findings: backups are finite; the sparse model has a necessary core of about 15 nodes over cheap modular redundancy; dense redundancy collapses in a phase transition. "Universal" here means a node's inclusion frequency across *pruning seeds of one trained model*. The report itself says "universality ≠ necessity", and that the terminal core is seed-dependent (Jaccard 0.36 between seed blocks).

**Closest overlap.** The report compares architectures (dense versus sparse) on redundancy and localization, and tests selectivity against an unrelated task, which is analogous to our collateral metric.

**Baselines needed.** Check our write-token localization for hidden backups. Iteratively exclude the top components and re-localize, to see whether BDH's 100% localization survives exclusion. Use matched-count random-ablation z-scores for collateral.

**What remains different.** It uses one trained model per arm and no training-seed replication, so "universality" means something different from our cross-seed sense. It has no transfer, no memory task and no compute accounting.

---

## Synthesis table

Legend: **Y** = yes, central; **P** = partial or limited (see note); **N** = no.

| # | Paper | Cross-seed variability (training seeds) measured? | Cross-model transfer? | Architecture comparison? | Discovery-cost accounting? | Memory tasks? |
|---|---|---|---|---|---|---|
| 1 | Dragon Hatchling | P (5 seeds, weight statistics only) | N | P (scaling vs GPT-2, behavioural) | N | P (in-context state/synapses, language) |
| 2 | Toy Model of Universality | Y (4 seeds/group; 50 for S5 MLP) | N | Y (MLP vs Transformer) | N | N |
| 3 | Mechanistic Evaluation (Transformers vs SSMs) | N (hyperparameter sweeps, no seed analysis found) | N | Y (7 architectures) | P (GPU-hours only) | Y (AR, ATR) |
| 4 | Attention-Head Stability | Y (50 refits; 5 for GPT-2-small) | N | P (GPT variants: depth, heads, optimiser) | N | N |
| 5 | DFA Cross-Model Circuit Transfer | N (across scale) | Y | P (Llama vs Qwen families) | P (qualitative amortisation, App. C) | P (factual retrieval in MIB) |
| 6 | Weight-Sparse Transformers | P (dense-seed loss correlation only) | P (dense↔sparse bridges) | Y (sparse vs dense) | N | N |
| 7 | How Linear Attention Remembers | N (one checkpoint each) | N | Y (GLA, GDN, hybrids) | N | Y (associative recall, edits, collateral) |
| 8 | Architecture, Not Scale | N | N | Y (MHA vs GQA, confounded) | P (heads-to-80% as effort proxy) | P (parametric factual recall) |
| 9 | Polymorphism Is Rotation | Y (5+5 toy seeds; 9 Pythia seeds) | Y (Procrustes: SAEs, steering, effects) | P (shared vs unshared I/O) | P (single-batch fit, not counted) | N |
| 10 | Circuit Evidence → Mechanistic Theory (ILP) | N (prompt splits only) | Y (retrieval needs target registry) | P (Pythia vs Llama) | N | P (semantic role binding) |
| 11 | Certified Circuits | N (certification seeds, not training seeds) | N (distribution shift, not models) | P (ResNet/ViT/GPT-2, not compared mechanistically) | N | N |
| 12 | MI as Statistical Estimation | N (data/method variance) | N | P (3 LMs, not the focus) | N | N |
| 13 | Exhausting Backup Circuits | N (pruning seeds on one model each) | N | Y (dense vs weight-sparse) | P (cost in nodes, not compute) | P (pronoun-gender binding) |

No source combines all five columns. The closest pairings are DFA (transfer and partial cost), Polymorphism (cross-seed and transfer) and How Linear Attention Remembers (memory and architecture). None of them measures how target-side discovery cost scales with architecture.

---

## Implications for the Phase 2 protocol

**Required baselines**
- **Regime B:** include single-batch orthogonal Procrustes (Polymorphism) *and* Hungarian or permutation matching on activations. For Transformer heads, add best-match attention-score cosine (Head Stability). Report which symmetry group each architecture needs. For BDH, test whether permutation alone suffices: positive ReLU neurons should break rotation symmetry.
- **Regime C:** include a DFA-style learned linear alignment of source node scores, trained with a soft clean/corrupt faithfulness loss, as a competitor to our few-shot calibration. Reuse DFA's controls: random W, scrambled source scores, permuted W, and depth-heuristic W (≈ our regime E).
- **Matched-budget target-only discovery** at every budget level. DFA states its regimes are *not* budget-matched, so this comparison is a gap we fill. It has to be done rigorously.
- **Memory intervention suite** from How Linear Attention Remembers: write block, donor write, state swap, output patch and restore, norm-matched random and control-component baselines, and a non-additivity test.
- **Position-wise restoration** at key, value and query (Mechanistic Evaluation), so that "write-token storage" maps onto induction versus direct retrieval. Check whether low-localization Transformer seeds use direct retrieval instead.
- **Backup or redundancy check:** exclude the top-k localized components and re-localize (Exhausting Backup Circuits), to see whether apparent localization hides alternatives.

**Required metrics and statistics**
- **Validate AP against exact patching or integrated gradients** for every architecture and seed. Polymorphism shows AP can anti-correlate with true effects at convergence, and Méloux shows EAP inflates variance. Top-k budgets chosen by AP alone are not trustworthy.
- **Within-seed bootstrap stability** (pairwise Jaccard of top-k sets, n ≥ 100; CV of edit success) as the noise ceiling against which cross-seed overlap and transfer are judged (Méloux; Certified Circuits).
- **Cross-seed effect-prediction correlation** (source-predicted against target-measured component effects, as in Polymorphism's Bar C) alongside edit success and collateral.
- **Concentration metrics:** components-to-80%-damage (Architecture, Not Scale) and circuit size at matched faithfulness (Gao et al.). Faithfulness-versus-budget curves with area under the curve (CPR-style, DFA/MIB).
- **More training seeds.** Three seeds per architecture is below every cross-seed study here (5–50). Aim for ≥10 targets per architecture and report confidence intervals over seeds. The pilot's 85/0/80% Transformer pattern shows that three seeds cannot estimate the distribution.
- **Explicit cost counts** (forward and backward passes, interventions, alignment-fitting passes), amortised over N targets. DFA only describes amortisation qualitatively. Include the cost of the source discovery and of any certification or bootstrap.

**Framing constraints**
- Do not claim novelty for cross-model circuit transfer (DFA; ILP), architecture-dependent localizability (Architecture, Not Scale; Gao et al.; Exhausting Backup Circuits), cross-seed alignment transfer (Polymorphism), cross-seed instability (Head Stability; Toy Universality), or write/state/read memory localization with edit/collateral metrics (How Linear Attention Remembers; Mechanistic Evaluation).
- Control training configuration. Weight decay changes head stability (Head Stability), so optimiser and weight decay must be matched across architectures, or ablated, before any stability difference is credited to architecture. The architecture comparison must not repeat the family confound of Architecture, Not Scale.
- Keep the weak/strong universality distinction separate (Toy Universality): "same mechanism class" versus "same components or coordinates". State which one each transfer regime relies on.
- Use "seed" only for training seeds. Several papers' "universality" or "stability" refers to pruning or subsampling seeds on one model.
- The pilot's BDH write-token localization was found post hoc. Phase 2 should pre-register the source-derived procedure and success thresholds before evaluating targets (as Polymorphism does with its bars).

---

## Novelty statement (conservative)

Cross-model circuit transfer, cross-seed instability, architecture-dependent localizability and causal localization of in-context memory are all established in prior work. Our contribution would be narrower. In controlled, matched-configuration training of BDH, softmax-attention and linear-attention models on synthetic key–value memory tasks, we measure how architectural inductive biases relate to the *amount of target-model causal discovery* (in counted forward and backward passes and interventions) needed to reach a given edit and collateral faithfulness across independently trained seeds. We compare zero-shot, alignment-based, few-shot and architecture-heuristic transfer against target-only discovery at matched budget, with within-seed bootstrap noise as the reference. This contribution holds only if architecture ablations isolate which constraints drive any difference.
