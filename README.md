# ntabfall26experiments

Research experiments, one per branch. The `main` branch only holds this index.

| Branch | Folder (local worktree) | Description |
|---|---|---|
| [`bdh-mech-interp`](../../tree/bdh-mech-interp) | `bdh-mech-interp/` | Mechanistic interpretability pilot: Dragon Hatchling (BDH) vs Transformer vs linear attention on synthetic memory tasks |
| [`experiment-2`](../../tree/experiment-2) | `experiment-2/` | Second experiment (separate agent) |

## Layout

Each experiment lives on its own orphan branch. Locally, each branch is checked out as a
git worktree in a subfolder of this directory (these subfolders are ignored on `main`):

```bash
git clone https://github.com/<user>/ntabfall26experiments.git && cd ntabfall26experiments
git worktree add bdh-mech-interp bdh-mech-interp
git worktree add experiment-2 experiment-2
```
