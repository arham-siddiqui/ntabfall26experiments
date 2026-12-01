# ntabfall26experiments

Research experiments. Each experiment is developed on its own branch. Finished or checkpointed work is merged into a folder of the same name on `main`.

| Project | Branch | Folder on `main` | Description |
|---|---|---|---|
| BDH mechanistic interpretability pilot | [`bdh-mech-interp`](../../tree/bdh-mech-interp) | [`bdh-mech-interp/`](bdh-mech-interp/) | Dragon Hatchling (BDH) vs softmax Transformer vs linear attention on synthetic memory tasks: training, representation analysis, causal memory interventions (3 seeds). Report: [`bdh-mech-interp/reports/PILOT_REPORT.md`](bdh-mech-interp/reports/PILOT_REPORT.md) |
| Warmth Without Sycophancy pilot | [`experiment-2`](../../tree/experiment-2) | [`experiment-2/`](experiment-2/) | Activation-space persona vectors and steering on Qwen2.5-3B-Instruct: warmth vs sycophancy geometry, steering sweeps, selective interventions vs prompt baselines on held-out factual and warmth prompts. Report: [`experiment-2/reports/PILOT_REPORT.md`](experiment-2/reports/PILOT_REPORT.md) |

## Layout

The `main` folders are subtree merges of the branches, so each folder keeps its branch's commit history (`git log -- bdh-mech-interp/`). To update a folder from its branch later:

```bash
git merge -s subtree -Xsubtree=bdh-mech-interp bdh-mech-interp
git merge -s subtree -Xsubtree=experiment-2 experiment-2
```

For active development, check each branch out as a worktree in `.worktrees/` (ignored on `main`), never at the path of its `main` folder. A worktree at the same path as a tracked `main` folder lets `main` checkouts overwrite or delete the branch's files:

```bash
git clone https://github.com/<user>/ntabfall26experiments.git && cd ntabfall26experiments
git worktree add .worktrees/bdh-mech-interp bdh-mech-interp
git worktree add .worktrees/experiment-2 experiment-2
```
