# BOQ Rate Anomaly Detector & QS Audit Queue

A Quantity Surveying (QS) and procurement risk platform that detects **abnormally priced BOQ line items**, **unbalanced / front-loaded contractor bids**, and **inflated or duplicate Running Account (RA) bill claims** using leakage-free statistical diagnostics, unsupervised ML, and **SHAP** explainability.

---

## Architecture

```mermaid
flowchart LR
    A[src/prepare_data.py<br/>6,000 BOQ Items / 40 Tenders] --> B[data/processed/<br/>boq_train.csv & boq_eval.csv]
    B --> C[src/features.py<br/>Median/MAD Z-Scores, Front-Loading, RA Ratios]
    C --> D[src/train_evaluate.py<br/>Rule Baseline vs. IsoForest vs. LOF]
    D --> E[SHAP TreeExplainer<br/>Per-Item QS Reason Codes]
    D --> F[reports/metrics.json]
    E --> G[reports/flagged_audit_queue.csv]
    F & G --> H[app/audit_app.py<br/>Interactive QS Audit Workbench]
    B & F & G --> I[tests/test_pipeline.py<br/>Leakage & Schema Verification]
```

---

## Feature Engineering (`src/features.py`)

All features are fit strictly on training tenders (`boq_train.csv`) with target labels (`is_anomaly`, `anomaly_type`) explicitly blocked from the input schema:

- **`rate_to_est_ratio` & `abs_log_rate_ratio`:** Symmetric detection of both high rate spikes (`> 2.5x`) and predatory underbids (`< 0.4x`).
- **`category_robust_z` & `abs_category_robust_z`:** Category-normalized robust Z-scores computed via training median and MAD (`0.6745 * (x - median) / MAD`).
- **`front_loading_index`:** Early-phase tender weight shift relative to engineer baseline interacted with item unit-rate premium.
- **`contractor_hist_deviation`:** Historical mean absolute log-rate deviation per contractor learned strictly from training tenders.
- **`ra_overclaim_ratio` & `ra_duplicate_count`:** Ratio of claimed RA quantity to BOQ quantity plus exact duplicate claim detection within contractor-category-tender groups.

---

## Evaluation Results (Held-Out 2,400 Eval Items / 16 Tenders, 5.0% Anomaly Rate)

| Model | Precision@50 | Precision@100 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| Rule-Based Statistical Baseline | 0.9600 | 0.9400 | 0.9545 | 0.9983 |
| **Isolation Forest (Unsupervised)** | **1.0000** | **0.9400** | **0.9199** | **0.9925** |
| Local Outlier Factor (k=120, novelty) | 0.6400 | 0.8100 | 0.7035 | 0.9921 |

---

## Business Impact

- **Targeted Pre-Award & RA Bill Audits:** Replaces manual spreadsheet sampling across thousands of BOQ lines with a ranked Top-K exception shortlist.
- **Zero-Label Unsupervised Deployment:** Trains purely on historical tender structures without requiring pre-labeled fraud logs in production.
- **Audit-Ready Transparency:** Every flagged line item ships with explicit SHAP drivers and plain-English QS reason codes for dispute resolution.

---

## Dashboard Preview

### Benchmark Comparison & Anomaly Score Distribution
![BOQ Benchmark Comparison and Score Distribution](assets/page1_overview.png)

### Ranked QS Audit Queue & Per-Item SHAP Explainability
![Ranked QS Audit Queue and SHAP Explainability Inspector](assets/page2_audit.png)

---

## Quickstart

```bash
cd boq-rate-anomaly-detector
source .venv/bin/activate
python run_pipeline.py
streamlit run app/audit_app.py
```

### Run Tests & Linter

```bash
pytest -v
ruff check .
```
