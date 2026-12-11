"""Automated tests for BOQ feature bounds, zero label leakage, and output schema integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLS, BOQFeatureTransformer
from src.train_evaluate import run_training_and_evaluation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


@pytest.fixture(scope="module")
def datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed train, eval, and full BOQ datasets."""
    train_path = PROCESSED_DIR / "boq_train.csv"
    eval_path = PROCESSED_DIR / "boq_eval.csv"
    full_path = PROCESSED_DIR / "boq_full.csv"
    if not (train_path.exists() and eval_path.exists() and full_path.exists()):
        pytest.fail("Processed BOQ datasets missing. Run `python run_pipeline.py` first.")
    return pd.read_csv(train_path), pd.read_csv(eval_path), pd.read_csv(full_path)


def test_dataset_dimensions_and_anomaly_rate(
    datasets: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify 5,000+ line items, 40 tenders, 12 contractors, 15 categories, ~5% anomalies."""
    train_df, eval_df, full_df = datasets
    assert len(full_df) >= 5000
    assert full_df["tender_id"].nunique() == 40
    assert full_df["contractor_id"].nunique() == 12
    assert full_df["work_category"].nunique() == 15

    # Clean tender-level split with zero overlap
    assert set(train_df["tender_id"]).isdisjoint(set(eval_df["tender_id"]))

    anom_rate = float(full_df["is_anomaly"].mean())
    assert 0.04 <= anom_rate <= 0.06, f"Unexpected anomaly rate: {anom_rate:.4f}"


def test_feature_bounds_and_integrity(
    datasets: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Ensure engineered features are finite, non-NaN, and respect physical domain bounds."""
    train_df, eval_df, _ = datasets
    transformer = BOQFeatureTransformer().fit(train_df)
    X_train = transformer.transform(train_df)
    X_eval = transformer.transform(eval_df)

    for df_feat in (X_train, X_eval):
        assert list(df_feat.columns) == FEATURE_COLS
        assert not df_feat.isna().any().any()
        assert np.isfinite(df_feat.to_numpy()).all()
        assert (df_feat["rate_to_est_ratio"] > 0).all()
        assert (df_feat["abs_log_rate_ratio"] >= 0).all()
        assert (df_feat["abs_category_robust_z"] >= 0).all()
        assert (df_feat["front_loading_index"] >= 0).all()
        assert (df_feat["contractor_hist_deviation"] >= 0).all()
        assert (df_feat["ra_overclaim_ratio"] >= 0).all()
        assert (df_feat["ra_duplicate_count"] >= 0).all()
        assert ((df_feat["item_quoted_share"] > 0) & (df_feat["item_quoted_share"] <= 1.0)).all()


def test_zero_label_leakage_during_unsupervised_training(
    datasets: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Verify training ignores labels completely: flipped or stripped labels give exact results."""
    train_df, eval_df, _ = datasets

    # 1. Transformer must work with labels stripped from train_df
    train_no_labels = train_df.drop(columns=["is_anomaly", "anomaly_type"])
    eval_no_labels = eval_df.drop(columns=["is_anomaly", "anomaly_type"])

    feat_orig = BOQFeatureTransformer().fit(train_df).transform(eval_df)
    feat_clean = BOQFeatureTransformer().fit(train_no_labels).transform(eval_no_labels)
    pd.testing.assert_frame_equal(feat_orig, feat_clean)

    # 2. Training & scoring must be invariant to flipping train_df labels
    train_flipped = train_df.copy()
    train_flipped["is_anomaly"] = 1 - train_flipped["is_anomaly"]
    train_flipped["anomaly_type"] = "flipped"

    m_orig = run_training_and_evaluation(train_df, eval_df, tmp_path / "run_orig")
    m_flip = run_training_and_evaluation(train_flipped, eval_df, tmp_path / "run_flip")

    assert m_orig["models"] == m_flip["models"]

    q_orig = pd.read_csv(tmp_path / "run_orig" / "flagged_audit_queue.csv")
    q_flip = pd.read_csv(tmp_path / "run_flip" / "flagged_audit_queue.csv")
    pd.testing.assert_frame_equal(q_orig, q_flip)


def test_output_schema_and_metrics_integrity() -> None:
    """Verify saved metrics.json and flagged_audit_queue.csv schemas and performance."""
    metrics_path = REPORTS_DIR / "metrics.json"
    queue_path = REPORTS_DIR / "flagged_audit_queue.csv"
    assert metrics_path.exists(), "Missing reports/metrics.json"
    assert queue_path.exists(), "Missing reports/flagged_audit_queue.csv"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for model_name in ("rule_baseline", "isolation_forest", "local_outlier_factor"):
        assert model_name in metrics["models"]
        for metric_key in ("precision_at_50", "precision_at_100", "pr_auc", "roc_auc"):
            val = metrics["models"][model_name][metric_key]
            assert 0.0 <= val <= 1.0, f"{model_name}.{metric_key} out of [0, 1]: {val}"

    # Verify unsupervised detectors achieve strong ranking performance
    iso = metrics["models"]["isolation_forest"]
    assert iso["roc_auc"] >= 0.85
    assert iso["precision_at_50"] >= 0.70

    queue = pd.read_csv(queue_path)
    required_cols = [
        "audit_rank",
        "item_id",
        "tender_id",
        "contractor_id",
        "work_category",
        "engineer_unit_rate",
        "quoted_unit_rate",
        "rate_to_est_ratio",
        "ra_overclaim_ratio",
        "anomaly_risk_score",
        "risk_tier",
        "reason_codes",
        "top_shap_drivers",
    ]
    for col in required_cols:
        assert col in queue.columns, f"Missing column {col} in flagged_audit_queue.csv"

    assert len(queue) >= 100
    assert queue["audit_rank"].is_monotonic_increasing
    assert queue["iso_score"].is_monotonic_decreasing
    assert queue["reason_codes"].notna().all()
    assert queue["top_shap_drivers"].notna().all()

    shap_cols = [f"shap_{col}" for col in FEATURE_COLS]
    for scol in shap_cols:
        assert scol in queue.columns
        assert np.isfinite(queue[scol]).all()
