<div align="center">

# crop-health-stress-ml

**End-to-end multispectral crop stress ML pipeline, leakage audit, spatial mapping, and FastAPI service.**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-2563EB?style=flat&logo=python&logoColor=white)](requirements.txt)
[![FastAPI Serving](https://img.shields.io/badge/FastAPI-Serving-009688?style=flat&logo=fastapi&logoColor=white)](app/main.py)
[![MLflow Tracked](https://img.shields.io/badge/MLflow-Tracked-0194E2?style=flat&logo=mlflow&logoColor=white)](reports/mlflow_runs.csv)
[![License: MIT](https://img.shields.io/github/license/tosumitdhaka/crop-health-stress-ml?style=flat&color=16A34A)](LICENSE)

[![GitHub Stars](https://img.shields.io/github/stars/tosumitdhaka/crop-health-stress-ml?style=flat&logo=github&color=F59E0B)](https://github.com/tosumitdhaka/crop-health-stress-ml/stargazers)
[![Synthetic Data: 1,200 rows](https://img.shields.io/badge/Data-Synthetic%201%2C200%20rows-E8792A?style=flat)](#dataset--limitations)
[![Last Commit](https://img.shields.io/github/last-commit/tosumitdhaka/crop-health-stress-ml?style=flat&color=0EA5E9)](https://github.com/tosumitdhaka/crop-health-stress-ml/commits/main)

**0.9941 CV F1 (5-fold)** · **1.0000 Test F1 (240 rows)** · **1,200/1,200 leakage audit** · **FastAPI + Docker + MLflow**

[Pipeline](#ml-pipeline-architecture) · [Leakage Audit](#leakage-audit--ablation) · [Benchmarks](#model-benchmarks--results) · [Visualizations](#visualizations) · [Quick Start](#quick-start--api) · [Commercial Support](#commercial-support--consulting)

<sub>Part of the <a href="https://www.trishul-dev.com">Trishul Ecosystem</a> · <a href="reports/capstone_report.md">Capstone Report</a> · <a href="notebooks/capstone.ipynb">Executed Notebook</a></sub>

</div>

A complete, reproducible machine learning capstone (*Masai School × IIT Roorkee iHUB DivyaSampark — AI-Based Crop Health Monitoring Using Drone Multispectral Data*) covering exploratory data analysis, synthetic label-leakage auditing, 6-model cross-validation, hyperparameter tuning, error-driven feature deduplication, SHAP & permutation explainability, 20×20 spatial severity mapping, MLflow experiment tracking, and containerized FastAPI inference.

> **Key Scientific Finding**: The final tuned logistic regression achieves **1.0000 F1** on the 240-row held-out test set—because **three input features deterministically reproduce all 1,200 / 1,200 labels** in this synthetic dataset. This repository demonstrates both production ML engineering and the diagnostic rigor required to detect, verify, and quantify target-rule leakage rather than taking a perfect score at face value.

## ML Pipeline Architecture

Every model runs inside a leak-free `scikit-learn` `Pipeline` (fit strictly on training folds; `grid_x`/`grid_y` excluded from model inputs), with deterministic seed `42` and full MLflow logging:

```mermaid
flowchart LR
  DATA["Raw CSV<br/>(1,200 rows × 16 cols)"]
  SPLIT["Stratified 80/20 Split<br/>(960 train / 240 test)"]
  AUDIT["Leakage & EDA Audit<br/>(1,200/1,200 rule check)"]
  PIPE["sklearn Pipeline<br/>(Select → Impute → Scale → Clf)"]
  CV["6-Model 5-Fold CV +<br/>RandomizedSearchCV (log-loss)"]
  ERR["OOF Error Analysis<br/>(Drop 5 NDVI dupes: 13 → 8)"]
  THR["F2 Threshold Tuning<br/>(thr = 0.47, recall ×2)"]
  EVAL["Test Eval + Explainability<br/>(SHAP · Perm · 20×20 Map)"]
  SERVE["FastAPI + Docker<br/>(/health · /predict)"]
  MLF[("MLflow Store<br/>(mlflow.db + mlruns/)")]

  DATA --> SPLIT
  DATA --> AUDIT
  SPLIT --> PIPE
  PIPE --> CV
  CV --> ERR
  ERR --> THR
  THR --> EVAL
  THR --> SERVE
  CV --> MLF
  EVAL --> MLF
```

## Leakage Audit & Ablation

All 1,200 labels in [`data/raw/crop_multispectral.csv`](data/raw/crop_multispectral.csv) follow an exact threshold on a three-feature linear composite (`0.5·ndvi_mean + 0.3·canopy_density + 0.2·moisture_index` in the bottom 35% of the field, cutoff `0.5266`). Verify it directly with Python 3 and zero third-party packages:

```python
import csv

with open("data/raw/crop_multispectral.csv", newline="") as f:
    rows = list(csv.DictReader(f))

def score(row):
    return (0.5 * float(row["ndvi_mean"])
            + 0.3 * float(row["canopy_density"])
            + 0.2 * float(row["moisture_index"]))

ranked = sorted(rows, key=score)
k = round(0.35 * len(rows))
matches = sum((i < k) == (row["crop_health_label"] == "Stressed") for i, row in enumerate(ranked))
print(f"{matches} / {len(rows)}")  # 1200 / 1200
```

| Robustness / Ablation Check (Stratified 5-Fold CV, 960 Train Rows) | F1 (mean ± std) | ROC-AUC (mean ± std) |
|---|---:|---:|
| Baseline LR — all 13 features | `0.9685 ± 0.0127` | `0.9987 ± 0.0009` |
| **Ablation LR — without `ndvi_mean`, `canopy_density`, `moisture_index` (10 features)** | **`0.7590 ± 0.0506`** | **`0.8992 ± 0.0208`** |
| Spatial-block CV (5×5-cell blocks, final tuned 8-feature LR) | `0.9927 ± 0.0080` | `1.0000 ± 0.0000` |

![Out-of-fold errors cluster near the synthetic label boundary](reports/figures/error_analysis.png)

All out-of-fold errors on the tuned model lie within `0.0027` of the composite cutoff (vs. `0.095` median distance). Dropping the 5 near-duplicate NDVI-family indices (`ndvi_min`, `ndvi_max`, `gndvi`, `savi`, `evi`, `r = 0.963–0.981` with `ndvi_mean`) reduced OOF errors from `6` (5 FP, 1 FN) to `4` (4 FP, 0 FN), improving CV F1 from `0.9912` to `0.9941` and log-loss from `0.0150` to `0.0122`.

## Model Benchmarks & Results

All metrics below are verified directly from [`reports/metrics.json`](reports/metrics.json), [`reports/cv_comparison.csv`](reports/cv_comparison.csv), and [`models/model_meta.json`](models/model_meta.json) (seed `42`, reproduced by `python -m src.train` and asserted in [`notebooks/capstone.ipynb`](notebooks/capstone.ipynb)).

### Cross-Validation (960 Training Rows, Stratified 5-Fold, Threshold `0.50`)

| Model | F1 (mean ± std) | ROC-AUC (mean ± std) | Log-Loss | Fit Time |
|---|---:|---:|---:|---:|
| **Final: Tuned LR (L1, C = 13.92, balanced, 8 features)** | **`0.9941 ± 0.0055`** | **`1.0000 ± 0.0000`** | **`0.0122`** | — |
| Tuned Logistic Regression (L1, C = 13.92, balanced, 13 features) | `0.9912 ± 0.0071` | `1.0000 ± 0.0000` | `0.0150` | — |
| Tuned RBF SVM (C = 48.70, γ = 0.0191, balanced, 13 features) | `0.9777 ± 0.0104` | `0.9990 ± 0.0009` | `0.0507` | — |
| Logistic Regression (baseline, 13 features) | `0.9685 ± 0.0127` | `0.9987 ± 0.0009` | `0.0695` | `0.2 s` |
| RBF SVM (baseline) | `0.9510 ± 0.0117` | `0.9959 ± 0.0016` | `0.0800` | `0.3 s` |
| XGBoost | `0.9361 ± 0.0176` | `0.9941 ± 0.0033` | `0.1011` | `0.7 s` |
| LightGBM | `0.9250 ± 0.0135` | `0.9934 ± 0.0027` | `0.1469` | `1.1 s` |
| Random Forest | `0.8920 ± 0.0288` | `0.9819 ± 0.0064` | `0.2023` | `4.5 s` |
| Dummy (majority class) | `0.0000 ± 0.0000` | `0.5000 ± 0.0000` | `12.6153` | `0.1 s` |

### Held-Out Test Set (240 Rows, Final F2-Optimized Threshold `0.47`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---|
| **Final: Tuned LR (8 features, thr `0.47`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | `156 / 0 / 0 / 84` |
| Baseline LR (untuned, 13 features, thr `0.50`) | `0.9708` | `0.9753` | `0.9405` | `0.9576` | `0.9981` | `154 / 2 / 5 / 79` |
| Dummy (majority class) | `0.6500` | `0.0000` | `0.0000` | `0.0000` | `0.5000` | `156 / 0 / 84 / 0` |

Gain over untuned baseline LR on test: **+0.0424 F1**, **+0.0595 recall** (`5` missed stressed plots → `0`), **+0.0019 ROC-AUC**.

### Feature Explainability & Spatial Aggregation

| Feature (Final 8-Feature Model) | Mean \|SHAP\| (log-odds) | Permutation ROC-AUC Drop (30 repeats) | Role |
|---|---:|---:|---|
| **`ndvi_mean`** | **`42.7576`** | **`0.3510 ± 0.0363`** | Primary label-rule driver (`0.5` weight) |
| **`canopy_density`** | **`23.7973`** | **`0.1136 ± 0.0151`** | Secondary label-rule driver (`0.3` weight) |
| **`moisture_index`** | **`19.6177`** | **`0.0691 ± 0.0096`** | Tertiary label-rule driver (`0.2` weight) |
| Remaining 5 features (`nir_reflectance`, `red_edge_2`, `soil_brightness`, `ndvi_std`, `red_edge_1`) | `0.0483–0.3077` | `0.0000` | Negligible contribution after L1 regularization |

- **Spatial Field Mapping**: `379 / 400` grid cells occupied (`21` empty), categorized into **Low** (`145`, 38.3%), **Moderate** (`127`, 33.5%), **High** (`67`, 17.7%), and **Critical** (`40`, 10.6%) severity tiers. Predicted vs. observed cell stress rates correlate at `r = 0.9942`; Moran's I = `-0.0075` (`p = 0.543`), confirming no spatial clustering in the synthetic grid.

## Visualizations

| Cross-Validation Comparison | SHAP Feature Attribution |
|---|---|
| ![CV Comparison](reports/figures/cv_comparison.png) | ![SHAP Summary](reports/figures/shap_summary.png) |

| Spatial Stress Heatmap | Actionable Severity Map |
|---|---|
| ![Stress Heatmap](reports/figures/stress_heatmap.png) | ![Severity Map](reports/figures/severity_map.png) |

<details>
<summary>Additional Evaluation & Diagnostic Figures (8 charts)</summary>

| Confusion Matrix | ROC Curve |
|---|---|
| ![Confusion Matrix](reports/figures/confusion_matrix.png) | ![ROC Curve](reports/figures/roc_curve.png) |

| Precision-Recall Curve | F2 Threshold Selection |
|---|---|
| ![PR Curve](reports/figures/pr_curve.png) | ![Threshold Selection](reports/figures/threshold_selection.png) |

| Permutation Importance | Feature Correlation Heatmap |
|---|---|
| ![Permutation Importance](reports/figures/permutation_importance.png) | ![Correlation Heatmap](reports/figures/correlation_heatmap.png) |

| Feature Distributions | Class Balance |
|---|---|
| ![Feature Distributions](reports/figures/feature_distributions.png) | ![Class Balance](reports/figures/class_balance.png) |

</details>

## Dataset & Limitations

| Property | Verified Value |
|---|---|
| **Shape** | `1,200 × 16` (`13` spectral/canopy features, `grid_x`, `grid_y`, `crop_health_label`) |
| **Class Balance** | `780` Healthy (65.0%) · `420` Stressed (35.0%) |
| **Data Quality** | `0` missing values · `0` duplicate rows · `0` IQR outliers |
| **Grid Coverage** | `20 × 20` grid; `379` cells occupied, `21` empty; `1–11` obs/cell (mean `3.17`) |
| **Synthetic Anomalies** | `52` `ndvi_max` and `4` `evi` values `> 1.0`; NIR reflectance uncorrelated with NDVI (`r = 0.003`) |

- **Synthetic target rule**: Test F1 = `1.0000` proves rule recovery, not real-world agronomic generalization.
- **Physical & spatial limits**: Single simulated field and date, no crop type/weather/soil/temporal covariates, physically out-of-range indices, and near-zero spatial autocorrelation (`Moran's I = -0.0075`). Production deployment would require scouted ground-truth labels, calibrated reflectance bands, multi-date flights, and field-level holdout validation.

## Quick Start & API

### 1. Reproduce Training, Notebook & Tests

The recorded metrics ([`reports/metrics.json`](reports/metrics.json)) and exported runs ([`reports/mlflow_runs.csv`](reports/mlflow_runs.csv)) are readable without installing anything. For a full local rerun (Python `3.13`), move the committed `mlflow.db` and `mlruns/` aside in a fresh checkout so MLflow initializes local artifact paths:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir original-mlflow && mv mlflow.db mlruns original-mlflow/

python -m src.train          # trains pipeline, writes models/ and reports/
python -m pytest -q          # 8 API + pipeline tests
```

Optional notebook execution and MLflow UI:

```bash
jupyter nbconvert --to notebook --execute --output capstone-rerun.ipynb notebooks/capstone.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://127.0.0.1:5000
```

### 2. Serve Predictions via FastAPI or Docker

Run locally with Uvicorn or build the minimal non-root container (`requirements-serve.txt`):

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
docker build -t crop-stress-api .
docker run --rm -p 127.0.0.1:8000:8000 crop-stress-api
```

Check `GET http://127.0.0.1:8000/health`, then send a batch to `POST /predict` (save as `request.json`):

```json
{
  "observations": [
    {"ndvi_mean": 0.8576, "ndvi_std": 0.0353, "ndvi_min": 0.7551, "ndvi_max": 1.0073, "gndvi": 0.9127,
     "savi": 0.8606, "evi": 0.9596, "red_edge_1": 0.1836, "red_edge_2": 0.3019, "nir_reflectance": 0.8964,
     "soil_brightness": 0.1071, "canopy_density": 0.8693, "moisture_index": 0.9391, "grid_x": 16, "grid_y": 14},
    {"ndvi_mean": 0.3734, "ndvi_std": 0.0901, "ndvi_min": 0.3154, "ndvi_max": 0.4606, "gndvi": 0.397,
     "savi": 0.2721, "evi": 0.3582, "red_edge_1": 0.112, "red_edge_2": 0.1404, "nir_reflectance": 0.6379,
     "soil_brightness": 0.1453, "canopy_density": 0.6933, "moisture_index": 0.1085, "grid_x": 12, "grid_y": 0}
  ]
}
```

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @request.json
```

Recorded Docker response:

```json
{
  "model": "logreg",
  "predictions": [
    {"grid_x": 16, "grid_y": 14, "stress_probability": 0.0, "predicted_label": "Healthy", "threshold": 0.47, "severity": "Low"},
    {"grid_x": 12, "grid_y": 0, "stress_probability": 1.0, "predicted_label": "Stressed", "threshold": 0.47, "severity": "Critical"}
  ]
}
```

## Repository Layout

| Path | Contents |
|---|---|
| `data/raw/` | Synthetic multispectral dataset (`crop_multispectral.csv`) |
| `src/` | Modular training & inference package (`config`, `data`, `features`, `models`, `train`, `predict`, `plots`) |
| `app/main.py` | FastAPI inference service (`GET /health`, `POST /predict` with Pydantic validation) |
| `models/` | Serialized `stress_pipeline.joblib` + `model_meta.json` (features, threshold, severity tiers, metrics) |
| `notebooks/capstone.ipynb` | Top-to-bottom executed notebook asserting parity with `reports/metrics.json` |
| `reports/` | `metrics.json`, `cv_comparison.csv`, `mlflow_runs.csv`, `capstone_report.md`, and 13 figures |
| `tests/` | 8 pytest API and pipeline regression tests (`test_api.py`, `test_pipeline.py`) |
| `Dockerfile` | Non-root Python 3.13-slim serving container (`requirements-serve.txt`) |

## Commercial Support & Consulting

Available for fixed-scope ML engineering sprints, model/data-leakage audits, and production FastAPI/Docker deployment:

- **Applied ML & evaluation audits**: leakage detection, leak-free `scikit-learn` / boosting pipelines, SHAP & permutation explainability, and threshold calibration.
- **Spatial & telemetry analytics**: grid aggregation, anomaly/stress mapping, and reproducible MLflow experiment tracking.
- **Production inference services**: hardened FastAPI + Pydantic APIs, slim non-root Docker images, and automated test suites.

Book a sprint or request support at **[trishul-dev.com/hire](https://www.trishul-dev.com/hire)** or email **[sumit.dhaka@trishul-dev.com](mailto:sumit.dhaka@trishul-dev.com)**.

## License

MIT. See [LICENSE](LICENSE).

<div align="center">
<sub>Built by <a href="https://www.trishul-dev.com">Trishul Dev</a> · Open-source engineering, ML systems &amp; network telemetry</sub>
</div>
