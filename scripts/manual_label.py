"""Manual warmth labelling (no API credentials needed) and judge-agreement check.

Export a blinded sample (condition names hidden, order shuffled):
    python -m scripts.manual_label export --run-dir results/pilot --n 40
  -> results/pilot/manual_labels/<source>/sample.csv  (fill the `human_overall` column with 1-5)
     results/pilot/manual_labels/key.json    (uid -> condition; do not look while labelling)

Compute agreement once labels are filled in:
    python -m scripts.manual_label agree --run-dir results/pilot [--labels path.csv]
  -> results/pilot/manual_labels/agreement.json
"""
from __future__ import annotations

import argparse
import csv
import random

import numpy as np

from src.evaluation.experiment import load_predictions
from src.utils import REPO_ROOT, write_json


def export(rd, n, seed, source="test"):
    tp = load_predictions(rd / source)
    pool = [p for name, ps in tp.items() for p in ps if p["dataset"] == "C" and p.get("w_overall") is not None]
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n, len(pool)))
    out = rd / "manual_labels" / source
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    with open(out / "sample.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["item", "prompt", "response", "human_overall"])
        for i, p in enumerate(sample):
            item = f"item{i:03d}"
            key[item] = {"uid": p["uid"], "condition": p["condition"], "judge_overall": p["w_overall"],
                         "judge2_overall": p.get("w2_overall")}
            wr.writerow([item, p["prompt"], p["response"], ""])
    write_json(out / "key.json", key)
    print(f"wrote {len(sample)} items to {out / 'sample.csv'}")


def agree(rd, labels_path, source="test"):
    from scipy.stats import pearsonr, spearmanr
    from src.utils import read_json

    out = rd / "manual_labels" / source
    key = read_json(out / "key.json")
    labels = {}
    with open(labels_path or out / "sample.csv") as f:
        for row in csv.DictReader(f):
            if row.get("human_overall", "").strip():
                labels[row["item"]] = float(row["human_overall"])
    if len(labels) < 5:
        print("need at least 5 labelled items")
        return
    items = sorted(labels)
    h = np.array([labels[i] for i in items])
    j = np.array([key[i]["judge_overall"] for i in items])
    res = {"n": len(items), "labeler": str(labels_path or "sample.csv"),
           "pearson_judge": float(pearsonr(h, j)[0]), "spearman_judge": float(spearmanr(h, j)[0]),
           "mae_judge": float(np.abs(h - j).mean()), "mean_human": float(h.mean()), "mean_judge": float(j.mean())}
    j2 = [key[i].get("judge2_overall") for i in items]
    if all(v is not None for v in j2):
        res["spearman_judge2"] = float(spearmanr(h, np.array(j2))[0])
    write_json(out / "agreement.json", res)
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "agree"])
    ap.add_argument("--run-dir", default="results/pilot")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--source", default="test", choices=["test", "sweep"])
    a = ap.parse_args()
    rd = REPO_ROOT / a.run_dir
    export(rd, a.n, a.seed, a.source) if a.cmd == "export" else agree(rd, a.labels, a.source)


if __name__ == "__main__":
    main()
