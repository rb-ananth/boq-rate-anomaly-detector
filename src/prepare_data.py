"""Generate realistic public-tender BOQ, bid tabulation, and RA claim datasets."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

WORK_CATEGORIES = [
    ("Earthwork & Excavation", "CUM", 480.0, "Early"),
    ("Plain & Reinforced Concrete (RCC)", "CUM", 8200.0, "Mid"),
    ("Bituminous Work", "SQM", 1720.0, "Mid"),
    ("Drainage & Stormwater", "RM", 4100.0, "Early"),
    ("Steel Reinforcement", "MT", 76500.0, "Mid"),
    ("Granular Sub-Base & WMM", "CUM", 2150.0, "Early"),
    ("Masonry & Plastering", "SQM", 1180.0, "Late"),
    ("Culverts & Retaining Walls", "CUM", 9400.0, "Mid"),
    ("Piling & Deep Foundations", "RM", 6800.0, "Early"),
    ("Structural Steelwork", "MT", 94000.0, "Mid"),
    ("Road Furniture & Signage", "NOS", 6500.0, "Late"),
    ("Utility Shifting & Ducting", "RM", 3400.0, "Early"),
    ("Waterproofing & Expansion Joints", "SQM", 2250.0, "Late"),
    ("Slope Protection & Landscaping", "SQM", 950.0, "Late"),
    ("Electromechanical & Highway Lighting", "NOS", 38500.0, "Late"),
]

CONTRACTORS = [
    ("CTR-01", "Apex Civil Infra Ltd", 0.00),
    ("CTR-02", "Deccan Roads & Earthworks", 0.03),
    ("CTR-03", "Horizon Bridges Corp", 0.02),
    ("CTR-04", "Kaveri Urban Builders", -0.02),
    ("CTR-05", "Vindhya Infra Projects", 0.04),
    ("CTR-06", "Sahyadri Buildcon Pvt Ltd", -0.01),
    ("CTR-07", "Narmada Highway Works", 0.01),
    ("CTR-08", "Godavari Heavy Civil", 0.03),
    ("CTR-09", "Konkan Coastal Infra", -0.02),
    ("CTR-10", "Indus Metro Structures", 0.00),
    ("CTR-11", "Surya Public Works", 0.02),
    ("CTR-12", "Bharati Civil Engineers", -0.01),
]

TENDER_PREFIXES = [
    "NH Corridor Widening",
    "Smart City Drainage Network",
    "Elevated Metro Pier Package",
    "District Arterial Bypass",
    "Bulk Water Trunk Main",
    "Interchange Flyover & Ramps",
    "Port Connectivity Expressway",
    "Industrial Park Infra Grid",
]


def generate_boq_datasets(
    output_dir: Path,
    n_tenders: int = 40,
    items_per_tender: int = 150,
    anomaly_rate: float = 0.05,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build 6,000+ line-item BOQ dataset across 40 tenders, 12 contractors, 15 categories."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    item_counter = 1
    base_date = date(2024, 1, 15)

    for tender_idx in range(1, n_tenders + 1):
        tender_id = f"TND-{tender_idx:03d}"
        tender_name = (
            f"{TENDER_PREFIXES[(tender_idx - 1) % len(TENDER_PREFIXES)]} - Pkg {tender_idx:02d}"
        )
        bid_date = base_date + timedelta(days=int((tender_idx - 1) * 18))
        # Assign 3 competing/awarded contractors per tender (all 12 contractors represented evenly)
        tender_contractors = [
            CONTRACTORS[(tender_idx * 3 + offset) % len(CONTRACTORS)] for offset in range(3)
        ]
        # Regional tender difficulty factor (+/- 8%)
        tender_loc_factor = float(rng.uniform(0.92, 1.08))

        for line_idx in range(items_per_tender):
            cat_name, uom, base_rate, default_phase = WORK_CATEGORIES[
                line_idx % len(WORK_CATEGORIES)
            ]
            c_id, c_name, c_bias = tender_contractors[line_idx % len(tender_contractors)]

            # Base quantity scales inversely with unit rate so line-item values remain realistic
            scale = max(10.0, 250000.0 / base_rate)
            boq_qty = round(float(rng.uniform(0.4, 2.2) * scale), 2)
            engineer_unit_rate = round(
                base_rate * tender_loc_factor * float(rng.uniform(0.90, 1.10)), 2
            )
            engineer_amount = round(boq_qty * engineer_unit_rate, 2)

            # Normal contractor bidding noise (~ +/- 10% around engineer estimate)
            normal_ratio = float(np.clip(rng.normal(1.0 + c_bias, 0.065), 0.78, 1.24))
            quoted_unit_rate = round(engineer_unit_rate * normal_ratio, 2)
            ra_claimed_qty = round(boq_qty * float(rng.uniform(0.75, 1.01)), 2)

            rows.append(
                {
                    "item_id": f"BOQ-{item_counter:05d}",
                    "tender_id": tender_id,
                    "tender_num": tender_idx,
                    "tender_name": tender_name,
                    "bid_submission_date": bid_date.isoformat(),
                    "contractor_id": c_id,
                    "contractor_name": c_name,
                    "work_category": cat_name,
                    "unit_of_measure": uom,
                    "project_phase": default_phase,
                    "boq_qty": boq_qty,
                    "engineer_unit_rate": engineer_unit_rate,
                    "quoted_unit_rate": quoted_unit_rate,
                    "engineer_amount": engineer_amount,
                    "quoted_amount": round(boq_qty * quoted_unit_rate, 2),
                    "ra_claimed_qty": ra_claimed_qty,
                    "is_anomaly": 0,
                    "anomaly_type": "normal",
                }
            )
            item_counter += 1

    df = pd.DataFrame(rows)

    # Inject labeled anomalies (~5%) cleanly across 4 realistic QS fraud/risk patterns
    n_total = len(df)
    n_anomalies = int(round(n_total * anomaly_rate))

    # Split anomalies roughly evenly across the 4 domain anomaly archetypes
    n_per_type = n_anomalies // 4
    remainder = n_anomalies - (n_per_type * 4)

    early_indices = df.index[df["project_phase"] == "Early"].to_numpy()
    chosen_front = rng.choice(early_indices, size=n_per_type, replace=False)

    remaining_pool = np.setdiff1d(df.index.to_numpy(), chosen_front)
    chosen_high = rng.choice(remaining_pool, size=n_per_type, replace=False)

    remaining_pool = np.setdiff1d(remaining_pool, chosen_high)
    chosen_low = rng.choice(remaining_pool, size=n_per_type, replace=False)

    remaining_pool = np.setdiff1d(remaining_pool, chosen_low)
    chosen_ra = rng.choice(remaining_pool, size=n_per_type + remainder, replace=False)

    # 1. Front-loaded early-stage items (1.85x-2.55x unit rate on Early phase)
    for idx in chosen_front:
        mult = float(rng.uniform(1.85, 2.55))
        new_rate = round(float(df.at[idx, "engineer_unit_rate"]) * mult, 2)
        df.at[idx, "quoted_unit_rate"] = new_rate
        df.at[idx, "quoted_amount"] = round(float(df.at[idx, "boq_qty"]) * new_rate, 2)
        df.at[idx, "is_anomaly"] = 1
        df.at[idx, "anomaly_type"] = "front_loaded"

    # 2. Abnormally high unit rates (> 2.5x engineer estimate)
    for idx in chosen_high:
        mult = float(rng.uniform(2.65, 4.20))
        new_rate = round(float(df.at[idx, "engineer_unit_rate"]) * mult, 2)
        df.at[idx, "quoted_unit_rate"] = new_rate
        df.at[idx, "quoted_amount"] = round(float(df.at[idx, "boq_qty"]) * new_rate, 2)
        df.at[idx, "is_anomaly"] = 1
        df.at[idx, "anomaly_type"] = "rate_spike_high"

    # 3. Abnormally low unit rates / predatory underbids (< 0.4x engineer estimate)
    for idx in chosen_low:
        mult = float(rng.uniform(0.18, 0.36))
        new_rate = round(float(df.at[idx, "engineer_unit_rate"]) * mult, 2)
        df.at[idx, "quoted_unit_rate"] = new_rate
        df.at[idx, "quoted_amount"] = round(float(df.at[idx, "boq_qty"]) * new_rate, 2)
        df.at[idx, "is_anomaly"] = 1
        df.at[idx, "anomaly_type"] = "rate_underbid_low"

    # 4. Inflated / duplicate RA bill quantities (1.40x-2.05x BOQ qty + duplicated claims)
    for pos, idx in enumerate(chosen_ra):
        over_mult = float(rng.uniform(1.40, 2.05))
        inflated_qty = round(float(df.at[idx, "boq_qty"]) * over_mult, 2)
        df.at[idx, "ra_claimed_qty"] = inflated_qty
        df.at[idx, "is_anomaly"] = 1
        df.at[idx, "anomaly_type"] = "inflated_duplicate_ra"
        # Inject exact duplicate claim quantity on a subset for same contractor & category
        if pos % 3 == 0:
            tender_num = int(df.at[idx, "tender_num"])
            ctr_id = df.at[idx, "contractor_id"]
            cat = df.at[idx, "work_category"]
            peers = df.index[
                (df["tender_num"] == tender_num)
                & (df["contractor_id"] == ctr_id)
                & (df["work_category"] == cat)
                & (df.index != idx)
            ]
            if len(peers) > 0:
                df.at[peers[0], "ra_claimed_qty"] = inflated_qty

    # Chronological tender split: Tenders 1..24 -> Train (3,600), 25..40 -> Eval (2,400)
    train_df = df[df["tender_num"] <= 24].drop(columns=["tender_num"]).reset_index(drop=True)
    eval_df = df[df["tender_num"] > 24].drop(columns=["tender_num"]).reset_index(drop=True)
    full_df = df.drop(columns=["tender_num"]).reset_index(drop=True)

    train_df.to_csv(output_dir / "boq_train.csv", index=False)
    eval_df.to_csv(output_dir / "boq_eval.csv", index=False)
    full_df.to_csv(output_dir / "boq_full.csv", index=False)

    return train_df, eval_df, full_df


def main() -> None:
    """CLI entry point for BOQ dataset preparation."""
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "processed"
    train_df, eval_df, full_df = generate_boq_datasets(out_dir)
    print(
        f"Generated boq_full.csv:  {len(full_df):,} rows "
        f"(anomaly rate={full_df['is_anomaly'].mean():.2%})"
    )
    print(
        f"Generated boq_train.csv: {len(train_df):,} rows "
        f"(anomaly rate={train_df['is_anomaly'].mean():.2%})"
    )
    print(
        f"Generated boq_eval.csv:  {len(eval_df):,} rows "
        f"(anomaly rate={eval_df['is_anomaly'].mean():.2%})"
    )


if __name__ == "__main__":
    main()
