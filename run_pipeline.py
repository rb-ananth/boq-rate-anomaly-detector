"""End-to-end pipeline runner: prepare BOQ data -> train/evaluate + SHAP -> pytest."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.prepare_data import generate_boq_datasets
from src.train_evaluate import run_training_and_evaluation


def main() -> int:
    """Execute the full BOQ Rate Anomaly Detector pipeline."""
    root = Path(__file__).resolve().parent
    processed_dir = root / "data" / "processed"
    reports_dir = root / "reports"

    print("[1/3] Generating BOQ & bid tabulation datasets (6,000 items / 40 tenders)...")
    train_df, eval_df, full_df = generate_boq_datasets(processed_dir, seed=42)
    print(
        f"  - Full: {len(full_df):,} | Train: {len(train_df):,} | Eval: {len(eval_df):,} "
        f"(anomaly rate: {full_df['is_anomaly'].mean():.2%})"
    )

    print("[2/3] Fitting unsupervised detectors, evaluating metrics, and generating SHAP queue...")
    metrics = run_training_and_evaluation(train_df, eval_df, reports_dir)
    print(json.dumps(metrics["models"], indent=2))

    print("[3/3] Running pytest validation suite...")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=str(root),
        check=False,
    )
    if result.returncode != 0:
        print("[ERROR] Test suite failed!")
        return result.returncode

    print("Pipeline completed cleanly. Reports saved to:", reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
