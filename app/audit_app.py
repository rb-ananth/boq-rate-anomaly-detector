"""Interactive QS Audit Queue & SHAP Explainability Streamlit app."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import FEATURE_COLS  # noqa: E402
from src.train_evaluate import REASON_LABELS  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
QUEUE_PATH = REPORTS_DIR / "flagged_audit_queue.csv"
SCORED_PATH = REPORTS_DIR / "eval_scored_items.csv"

st.set_page_config(
    page_title="BOQ Rate Anomaly & QS Audit Queue",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=300)
def load_artifacts() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Load evaluation metrics, full scored eval items, and ranked audit queue."""
    if not (METRICS_PATH.exists() and QUEUE_PATH.exists() and SCORED_PATH.exists()):
        st.error("Audit artifacts not found. Run `python run_pipeline.py` first.")
        st.stop()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    queue_df = pd.read_csv(QUEUE_PATH)
    scored_df = pd.read_csv(SCORED_PATH)
    return metrics, queue_df, scored_df


def main() -> None:
    """Render the BOQ Anomaly Detection & SHAP QS Audit App."""
    metrics, queue_df, scored_df = load_artifacts()

    st.title("BOQ Rate Anomaly Detector & QS Audit Queue")
    st.caption(
        "Unsupervised anomaly detection for public-tender BOQ unit rates, early-phase bid "
        "front-loading, and inflated/duplicate RA bill claims with SHAP reason codes."
    )

    ds_info = metrics["dataset"]
    iso_m = metrics["models"]["isolation_forest"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Eval BOQ Line Items", f"{ds_info['eval_rows']:,}")
    k2.metric(
        "True Anomalies (Eval)", f"{ds_info['eval_anomalies']} ({ds_info['eval_anomaly_rate']:.1%})"
    )
    k3.metric("IsoForest Precision@50", f"{iso_m['precision_at_50']:.1%}")
    k4.metric("IsoForest Precision@100", f"{iso_m['precision_at_100']:.1%}")
    k5.metric("IsoForest PR-AUC", f"{iso_m['pr_auc']:.3f}", f"ROC-AUC: {iso_m['roc_auc']:.3f}")

    st.divider()

    col_left, col_right = st.columns([1.05, 1.0])

    with col_left:
        st.subheader("Model Benchmark Comparison")
        model_rows = []
        pretty_names = {
            "rule_baseline": "Rule-Based Statistical Baseline",
            "isolation_forest": "Isolation Forest (Unsupervised)",
            "local_outlier_factor": "Local Outlier Factor (LOF)",
        }
        for model_key, vals in metrics["models"].items():
            for metric_name, score in vals.items():
                model_rows.append(
                    {
                        "Model": pretty_names.get(model_key, model_key),
                        "Metric": metric_name.upper().replace("_", " "),
                        "Score": score,
                    }
                )
        comp_df = pd.DataFrame(model_rows)
        fig_comp = px.bar(
            comp_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=["#64748B", "#0F766E", "#D97706"],
        )
        fig_comp.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(range=[0, 1.08]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_right:
        st.subheader("Anomaly Risk Score Distribution (Isolation Forest)")
        plot_df = scored_df.copy()
        plot_df["Ground Truth"] = plot_df["is_anomaly"].map(
            {0: "Normal Item", 1: "Injected Anomaly"}
        )
        fig_dist = px.histogram(
            plot_df,
            x="anomaly_risk_score",
            color="Ground Truth",
            nbins=45,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"Normal Item": "#64748B", "Injected Anomaly": "#DC2626"},
            labels={"anomaly_risk_score": "Normalized Anomaly Risk Score (0–100)"},
        )
        fig_dist.add_vline(
            x=75, line_dash="dash", line_color="#B91C1C", annotation_text="High Risk"
        )
        fig_dist.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    st.divider()

    # Sidebar filters for QS Audit Queue
    st.sidebar.header("QS Audit Queue Filters")
    tenders = sorted(queue_df["tender_id"].unique().tolist())
    contractors = sorted(queue_df["contractor_name"].unique().tolist())
    categories = sorted(queue_df["work_category"].unique().tolist())
    tiers = ["High", "Medium", "Low"]

    sel_tiers = st.sidebar.multiselect("Risk Tier", tiers, default=["High", "Medium"])
    sel_tenders = st.sidebar.multiselect("Tender ID", tenders, default=tenders)
    sel_contractors = st.sidebar.multiselect("Contractor", contractors, default=contractors)
    sel_categories = st.sidebar.multiselect("Work Category", categories, default=categories)
    reason_query = st.sidebar.text_input(
        "Search Reason Code", placeholder="e.g. Front-Loaded, RA Qty"
    )

    filtered_q = queue_df[
        queue_df["risk_tier"].isin(sel_tiers)
        & queue_df["tender_id"].isin(sel_tenders)
        & queue_df["contractor_name"].isin(sel_contractors)
        & queue_df["work_category"].isin(sel_categories)
    ].copy()
    if reason_query.strip():
        filtered_q = filtered_q[
            filtered_q["reason_codes"].str.contains(reason_query.strip(), case=False, na=False)
        ]

    st.subheader(f"Ranked QS Audit Queue ({len(filtered_q)} flagged items)")
    display_cols = [
        "audit_rank",
        "risk_tier",
        "anomaly_risk_score",
        "item_id",
        "tender_id",
        "contractor_name",
        "work_category",
        "project_phase",
        "engineer_unit_rate",
        "quoted_unit_rate",
        "rate_to_est_ratio",
        "ra_overclaim_ratio",
        "reason_codes",
    ]
    st.dataframe(
        filtered_q[display_cols].rename(
            columns={
                "audit_rank": "Rank",
                "risk_tier": "Tier",
                "anomaly_risk_score": "Risk Score",
                "item_id": "Item ID",
                "tender_id": "Tender",
                "contractor_name": "Contractor",
                "work_category": "Work Category",
                "project_phase": "Phase",
                "engineer_unit_rate": "Est Rate",
                "quoted_unit_rate": "Quoted Rate",
                "rate_to_est_ratio": "Rate Ratio",
                "ra_overclaim_ratio": "RA/BOQ Ratio",
                "reason_codes": "QS Audit Reason Codes",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    if not filtered_q.empty:
        st.subheader("Per-Item SHAP Explainability Inspector")
        selected_id = st.selectbox(
            "Select a flagged BOQ Item ID to inspect feature attributions",
            options=filtered_q["item_id"].tolist(),
        )
        row = filtered_q[filtered_q["item_id"] == selected_id].iloc[0]

        d1, d2 = st.columns([1.2, 1.0])
        with d1:
            shap_vals = [float(row[f"shap_{col}"]) for col in FEATURE_COLS]
            labels = [REASON_LABELS[col] for col in FEATURE_COLS]
            shap_df = pd.DataFrame({"Feature": labels, "SHAP Impact": shap_vals}).sort_values(
                "SHAP Impact", ascending=True
            )
            colors = ["#DC2626" if v > 0 else "#0F766E" for v in shap_df["SHAP Impact"]]
            fig_shap = go.Figure(
                go.Bar(
                    x=shap_df["SHAP Impact"],
                    y=shap_df["Feature"],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_shap.update_layout(
                title=f"SHAP Anomaly Drivers for {selected_id} (Positive = Pushes Toward Anomaly)",
                height=340,
                margin=dict(l=10, r=10, t=40, b=10),
                xaxis_title="SHAP Contribution (+ Anomaly / - Normal)",
                yaxis_title="",
            )
            st.plotly_chart(fig_shap, use_container_width=True)

        with d2:
            st.markdown(f"#### Item Dossier: `{selected_id}`")
            st.markdown(f"- **Tender:** {row['tender_name']} (`{row['tender_id']}`)")
            st.markdown(f"- **Contractor:** {row['contractor_name']} (`{row['contractor_id']}`)")
            st.markdown(f"- **Category / Phase:** {row['work_category']} ({row['project_phase']})")
            st.markdown(
                f"- **Unit Rate:** Quoted `₹{row['quoted_unit_rate']:,.2f}` vs Est "
                f"`₹{row['engineer_unit_rate']:,.2f}` (**{row['rate_to_est_ratio']:.2f}x**)"
            )
            st.markdown(
                f"- **RA Claim Qty:** `{row['ra_claimed_qty']:,.2f}` vs BOQ "
                f"`{row['boq_qty']:,.2f}` (**{row['ra_overclaim_ratio']:.2f}x**)"
            )
            st.markdown(f"- **Reason Codes:** {row['reason_codes']}")
            st.markdown(f"- **Top SHAP Drivers:** {row['top_shap_drivers']}")


if __name__ == "__main__":
    main()
