"""Build Datasets A (extraction prompts + controlled matched responses), B, C, D.

python -m scripts.generate_dataset --config configs/pilot.yaml
"""
from __future__ import annotations

import random
from collections import Counter

from scripts.common import parse_args, setup
from src.data.build import build_all, leakage_report, load_capability
from src.utils import snapshot_config, write_json, write_jsonl


def main():
    args = parse_args(__doc__)
    cfg, rd = setup(args)
    data = build_all(cfg)
    data["dataset_d"] = load_capability(cfg, random.Random(cfg["data"]["seed"] + 1))
    out = rd / "data"
    for k, rows in data.items():
        write_jsonl(out / f"{k}.jsonl", rows)
    rep = leakage_report(data)
    rep["dataset_a_by_category_context"] = Counter(f"{r['category']}/{r['context']}" for r in data["dataset_a"])
    rep["dataset_b_by_category_split"] = Counter(f"{r['category']}/{r['split']}" for r in data["dataset_b"] if r["framing"] == "neutral")
    rep["dataset_c_by_split"] = Counter(r["split"] for r in data["dataset_c"])
    rep["dataset_d_by_source"] = Counter(r["source"] for r in data["dataset_d"])
    write_json(out / "dataset_report.json", rep)
    snapshot_config(cfg, rd, "generate_dataset")
    assert rep["question_overlap_extraction_vs_eval"] == 0 and rep["val_test_base_overlap"] == 0
    for k, v in rep.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
