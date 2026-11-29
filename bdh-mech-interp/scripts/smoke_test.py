"""End-to-end CPU smoke test: tiny models, few steps, full pipeline (train -> analyse -> intervene -> report).

python -m scripts.smoke_test
Results land in results/smoke/ and are NOT experimental findings.
"""

import shutil
import subprocess
import sys

from src.utils import ROOT


def main():
    out = ROOT / "results" / "smoke"
    shutil.rmtree(out, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "scripts.run_pilot", "--config", "configs/smoke.yaml"], cwd=ROOT, check=True)
    expected = [
        "bdh/seed0/metrics.json", "transformer/seed0/metrics.json", "linear_attention/seed0/metrics.json",
        "analysis/probes.csv", "analysis/activation_stats.csv", "interventions/bdh_seed0.csv.gz",
        "interventions/examples.json", "summary_metrics.json", "report/PILOT_REPORT.md",
    ]
    missing = [e for e in expected if not (out / e).exists()]
    if missing:
        sys.exit(f"[smoke] FAILED, missing outputs: {missing}")
    print("[smoke] OK: full pipeline ran end to end (results/smoke, report at results/smoke/report/PILOT_REPORT.md)")


if __name__ == "__main__":
    main()
