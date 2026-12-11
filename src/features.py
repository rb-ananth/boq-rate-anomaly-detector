"""Leakage-free feature engineering and statistical baselines for BOQ anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Explicitly whitelist allowed input columns so target labels can NEVER leak into features
ALLOWED_INPUT_COLS = [
    "item_id",
    "tender_id",
    "tender_name",
    "bid_submission_date",
    "contractor_id",
    "contractor_name",
    "work_category",
    "unit_of_measure",
    "project_phase",
    "boq_qty",
    "engineer_unit_rate",
    "quoted_unit_rate",
    "engineer_amount",
    "quoted_amount",
    "ra_claimed_qty",
]

FEATURE_COLS = [
    "rate_to_est_ratio",
    "abs_log_rate_ratio",
    "category_robust_z",
    "abs_category_robust_z",
    "front_loading_index",
    "contractor_hist_deviation",
    "ra_overclaim_ratio",
    "ra_duplicate_count",
    "item_quoted_share",
]


@dataclass
class BOQFeatureTransformer:
    """Fit category and contractor reference statistics on training data without label access."""

    cat_medians: dict[str, float] = field(default_factory=dict)
    cat_mads: dict[str, float] = field(default_factory=dict)
    contractor_dev: dict[str, float] = field(default_factory=dict)
    global_median_log_ratio: float = 0.0
    global_mad_log_ratio: float = 0.05
    global_contractor_dev: float = 0.05
    is_fitted: bool = False

    @staticmethod
    def _sanitize_input(df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in ALLOWED_INPUT_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        return df[ALLOWED_INPUT_COLS].copy()

    def fit(self, train_df: pd.DataFrame) -> BOQFeatureTransformer:
        """Learn category median/MAD and contractor historical rate deviation from train_df."""
        clean = self._sanitize_input(train_df)
        ratio = np.clip(
            clean["quoted_unit_rate"].to_numpy(dtype=float)
            / np.maximum(clean["engineer_unit_rate"].to_numpy(dtype=float), 1e-6),
            1e-4,
            100.0,
        )
        log_ratio = np.log(ratio)
        abs_log_ratio = np.abs(log_ratio)

        clean["_log_ratio"] = log_ratio
        clean["_abs_log_ratio"] = abs_log_ratio

        self.global_median_log_ratio = float(np.median(log_ratio))
        global_mad = float(np.median(np.abs(log_ratio - self.global_median_log_ratio)))
        self.global_mad_log_ratio = max(global_mad, 0.03)
        self.global_contractor_dev = float(np.mean(abs_log_ratio))

        self.cat_medians = {}
        self.cat_mads = {}
        for cat, grp in clean.groupby("work_category"):
            med = float(np.median(grp["_log_ratio"]))
            mad = float(np.median(np.abs(grp["_log_ratio"] - med)))
            self.cat_medians[str(cat)] = med
            self.cat_mads[str(cat)] = max(mad, 0.03)

        self.contractor_dev = {
            str(cid): float(val)
            for cid, val in clean.groupby("contractor_id")["_abs_log_ratio"].mean().items()
        }
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered feature matrix strictly from allowed input columns."""
        if not self.is_fitted:
            raise RuntimeError("BOQFeatureTransformer must be fitted before calling transform().")

        clean = self._sanitize_input(df)

        boq_qty = np.maximum(clean["boq_qty"].to_numpy(dtype=float), 1e-6)
        eng_rate = np.maximum(clean["engineer_unit_rate"].to_numpy(dtype=float), 1e-6)
        quoted_rate = np.maximum(clean["quoted_unit_rate"].to_numpy(dtype=float), 1e-6)
        ra_qty = np.maximum(clean["ra_claimed_qty"].to_numpy(dtype=float), 0.0)

        rate_to_est_ratio = np.clip(quoted_rate / eng_rate, 1e-4, 100.0)
        log_ratio = np.log(rate_to_est_ratio)
        abs_log_rate_ratio = np.abs(log_ratio)

        cat_med = clean["work_category"].map(self.cat_medians).fillna(self.global_median_log_ratio)
        cat_mad = clean["work_category"].map(self.cat_mads).fillna(self.global_mad_log_ratio)
        category_robust_z = 0.6745 * (log_ratio - cat_med.to_numpy()) / cat_mad.to_numpy()
        abs_category_robust_z = np.abs(category_robust_z)

        # Tender-level early-phase weight ratio vs engineer baseline
        is_early = (clean["project_phase"] == "Early").astype(float)
        clean["_early_est_amt"] = clean["engineer_amount"] * is_early
        clean["_early_quoted_amt"] = clean["quoted_amount"] * is_early

        tender_totals = clean.groupby("tender_id", as_index=False).agg(
            tender_est_total=("engineer_amount", "sum"),
            tender_quoted_total=("quoted_amount", "sum"),
            tender_early_est=("_early_est_amt", "sum"),
            tender_early_quoted=("_early_quoted_amt", "sum"),
        )
        tender_totals["early_est_share"] = tender_totals["tender_early_est"] / np.maximum(
            tender_totals["tender_est_total"], 1e-6
        )
        tender_totals["early_quoted_share"] = tender_totals["tender_early_quoted"] / np.maximum(
            tender_totals["tender_quoted_total"], 1e-6
        )
        tender_totals["tender_front_load_ratio"] = tender_totals["early_quoted_share"] / np.maximum(
            tender_totals["early_est_share"], 1e-6
        )

        merged = clean.merge(
            tender_totals[["tender_id", "tender_quoted_total", "tender_front_load_ratio"]],
            on="tender_id",
            how="left",
        )
        front_loading_index = np.where(
            merged["project_phase"] == "Early",
            merged["tender_front_load_ratio"].to_numpy() * rate_to_est_ratio,
            1.0,
        )

        contractor_hist_deviation = (
            clean["contractor_id"]
            .map(self.contractor_dev)
            .fillna(self.global_contractor_dev)
            .to_numpy(dtype=float)
        )

        ra_overclaim_ratio = np.clip(ra_qty / boq_qty, 0.0, 20.0)

        # Detect duplicate claimed quantities within same tender + contractor + work category
        clean["_ra_rounded"] = np.round(ra_qty, 2)
        dup_counts = (
            clean.groupby(["tender_id", "contractor_id", "work_category", "_ra_rounded"])["item_id"]
            .transform("count")
            .to_numpy(dtype=float)
            - 1.0
        )
        ra_duplicate_count = np.maximum(0.0, dup_counts)

        item_quoted_share = clean["quoted_amount"].to_numpy(dtype=float) / np.maximum(
            merged["tender_quoted_total"].to_numpy(dtype=float), 1e-6
        )

        features = pd.DataFrame(
            {
                "rate_to_est_ratio": rate_to_est_ratio,
                "abs_log_rate_ratio": abs_log_rate_ratio,
                "category_robust_z": category_robust_z,
                "abs_category_robust_z": abs_category_robust_z,
                "front_loading_index": front_loading_index,
                "contractor_hist_deviation": contractor_hist_deviation,
                "ra_overclaim_ratio": ra_overclaim_ratio,
                "ra_duplicate_count": ra_duplicate_count,
                "item_quoted_share": item_quoted_share,
            },
            index=df.index,
        )
        return features[FEATURE_COLS]
