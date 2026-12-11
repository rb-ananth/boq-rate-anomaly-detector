"""Unsupervised anomaly detection, evaluation, and SHAP audit queue generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLS, BOQFeatureTransformer

REASON_LABELS = {
    "rate_to_est_ratio": "Unit Rate Ratio vs Est",
    "abs_log_rate_ratio": "Extreme Unit Rate Deviation",
    "category_robust_z": "Category Robust Z-Score",
    "abs_category_robust_z": "Category Peer Rate Outlier",
    "front_loading_index": "Early-Phase Front-Loading",
    "contractor_hist_deviation": "Contractor Historical Deviation",
    "ra_overclaim_ratio": "RA Qty Overclaim (> BOQ Qty)",
    "ra_duplicate_count": "Duplicate RA Claim Qty",
    "item_quoted_share": "High Tender Value Concentration",
}


def compute_rule_baseline_scores(X_feat: pd.DataFrame) -> np.ndarray:
    """Deterministic statistical rule baseline score combining rate, front-load, and RA signals."""
    rate_ratio = X_feat["rate_to_est_ratio"].to_numpy()
    abs_z = X_feat["abs_category_robust_z"].to_numpy()
    front_idx = X_feat["front_loading_index"].to_numpy()
    ra_ratio = X_feat["ra_overclaim_ratio"].to_numpy()
    ra_dups = X_feat["ra_duplicate_count"].to_numpy()

    extreme_rate_flag = ((rate_ratio > 2.5) | (rate_ratio < 0.4)).astype(float)
    z_excess = np.maximum(0.0, abs_z - 2.0)
    front_excess = np.maximum(0.0, front_idx - 1.45)
    ra_excess = np.maximum(0.0, ra_ratio - 1.12)

    score = (
        z_excess * 0.85
        + extreme_rate_flag * 2.0
        + front_excess * 1.4
        + ra_excess * 4.5
        + ra_dups * 1.5
    )
    return score


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Compute Precision@K on descending anomaly scores."""
    top_k_idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[top_k_idx]))


def evaluate_detector(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Evaluate ranking and threshold-free metrics against held-out labels."""
    return {
        "precision_at_50": round(precision_at_k(y_true, scores, 50), 4),
        "precision_at_100": round(precision_at_k(y_true, scores, 100), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
    }


def build_reason_codes(row_feat: pd.Series, shap_row: np.ndarray) -> tuple[str, str]:
    """Translate domain triggers and top positive SHAP contributors into QS audit reason codes."""
    reasons: list[str] = []
    if row_feat["rate_to_est_ratio"] > 2.5:
        reasons.append(f"Rate Spike ({row_feat['rate_to_est_ratio']:.2f}x Est)")
    elif row_feat["rate_to_est_ratio"] < 0.4:
        reasons.append(f"Underbid (<0.4x Est: {row_feat['rate_to_est_ratio']:.2f}x)")

    if row_feat["front_loading_index"] > 1.50:
        reasons.append(f"Front-Loaded Early Item (idx={row_feat['front_loading_index']:.2f})")

    if row_feat["ra_overclaim_ratio"] > 1.15:
        reasons.append(f"Inflated RA Qty ({row_feat['ra_overclaim_ratio']:.2f}x BOQ)")

    if row_feat["ra_duplicate_count"] >= 1.0:
        reasons.append("Duplicate RA Claim Qty")

    if row_feat["abs_category_robust_z"] > 2.5 and len(reasons) == 0:
        reasons.append(f"Category Outlier (|Z|={row_feat['abs_category_robust_z']:.2f})")

    # Rank top 2 SHAP drivers pushing score toward anomaly (positive anomaly SHAP)
    top_idx = np.argsort(shap_row)[::-1][:2]
    shap_drivers = [f"{REASON_LABELS[FEATURE_COLS[i]]} ({shap_row[i]:+.3f})" for i in top_idx]

    if not reasons:
        reasons.append(f"Multivariate Outlier ({REASON_LABELS[FEATURE_COLS[top_idx[0]]]})")

    return " | ".join(reasons), " ; ".join(shap_drivers)


def run_training_and_evaluation(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    reports_dir: Path,
    top_queue_n: int = 250,
) -> dict:
    """Fit unsupervised models on training features only and export SHAP audit queue."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Strict zero-leakage: fit transformer & scaler on training features without labels
    transformer = BOQFeatureTransformer().fit(train_df)
    X_train_feat = transformer.transform(train_df)
    X_eval_feat = transformer.transform(eval_df)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_feat)
    X_eval_scaled = scaler.transform(X_eval_feat)

    # 1. Rule-based statistical baseline
    rule_scores = compute_rule_baseline_scores(X_eval_feat)

    # 2. Isolation Forest (unsupervised)
    iso_forest = IsolationForest(
        n_estimators=300,
        contamination=0.05,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_scaled)
    # Negate score_samples so higher score = stronger anomaly
    iso_scores = -iso_forest.score_samples(X_eval_scaled)

    # 3. Local Outlier Factor (unsupervised novelty=True; k=120 > anomaly cluster size)
    lof = LocalOutlierFactor(
        n_neighbors=120,
        contamination=0.05,
        novelty=True,
        n_jobs=-1,
    )
    lof.fit(X_train_scaled)
    lof_scores = -lof.score_samples(X_eval_scaled)

    # Evaluate against held-out ground-truth anomaly labels
    y_eval = eval_df["is_anomaly"].to_numpy(dtype=int)
    model_metrics = {
        "rule_baseline": evaluate_detector(y_eval, rule_scores),
        "isolation_forest": evaluate_detector(y_eval, iso_scores),
        "local_outlier_factor": evaluate_detector(y_eval, lof_scores),
    }

    best_model = max(model_metrics, key=lambda m: model_metrics[m]["pr_auc"])

    # SHAP explanations for Isolation Forest (negated so +SHAP => more anomalous)
    explainer = shap.TreeExplainer(iso_forest)
    raw_shap = np.asarray(explainer.shap_values(X_eval_scaled))
    anomaly_shap = -raw_shap

    # Build full scored eval dataframe for distribution plots & ranked audit queue
    eval_scored = eval_df.copy()
    for col in FEATURE_COLS:
        eval_scored[col] = X_eval_feat[col].to_numpy()
    eval_scored["rule_score"] = rule_scores
    eval_scored["iso_score"] = iso_scores
    eval_scored["lof_score"] = lof_scores
    # Normalize Isolation Forest score to [0, 100] risk index for QS triage
    s_min, s_max = float(iso_scores.min()), float(iso_scores.max())
    eval_scored["anomaly_risk_score"] = np.round(
        ((iso_scores - s_min) / max(s_max - s_min, 1e-9)) * 100.0, 2
    )

    for idx, col in enumerate(FEATURE_COLS):
        eval_scored[f"shap_{col}"] = np.round(anomaly_shap[:, idx], 5)

    reason_codes_list: list[str] = []
    shap_drivers_list: list[str] = []
    for pos in range(len(eval_scored)):
        rc, sd = build_reason_codes(X_eval_feat.iloc[pos], anomaly_shap[pos])
        reason_codes_list.append(rc)
        shap_drivers_list.append(sd)

    eval_scored["reason_codes"] = reason_codes_list
    eval_scored["top_shap_drivers"] = shap_drivers_list
    eval_scored["risk_tier"] = pd.cut(
        eval_scored["anomaly_risk_score"],
        bins=[-0.01, 55.0, 75.0, 100.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    # Rank descending by Isolation Forest score
    ranked_eval = eval_scored.sort_values("iso_score", ascending=False).reset_index(drop=True)
    ranked_eval.insert(0, "audit_rank", np.arange(1, len(ranked_eval) + 1))

    # Save full eval scores & top-N flagged audit shortlist
    ranked_eval.to_csv(reports_dir / "eval_scored_items.csv", index=False)
    shortlist = ranked_eval.head(top_queue_n).copy()
    shortlist.to_csv(reports_dir / "flagged_audit_queue.csv", index=False)

    metrics_payload = {
        "dataset": {
            "train_rows": int(len(train_df)),
            "eval_rows": int(len(eval_df)),
            "eval_anomalies": int(y_eval.sum()),
            "eval_anomaly_rate": round(float(y_eval.mean()), 4),
            "feature_count": len(FEATURE_COLS),
        },
        "models": model_metrics,
        "best_model_by_pr_auc": best_model,
        "audit_queue_size": int(len(shortlist)),
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return metrics_payload


def main() -> None:
    """CLI entry point for model training, evaluation, and SHAP queue generation."""
    root = Path(__file__).resolve().parent.parent
    processed_dir = root / "data" / "processed"
    reports_dir = root / "reports"

    train_df = pd.read_csv(processed_dir / "boq_train.csv")
    eval_df = pd.read_csv(processed_dir / "boq_eval.csv")

    payload = run_training_and_evaluation(train_df, eval_df, reports_dir)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
