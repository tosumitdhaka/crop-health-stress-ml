<div align="center">

# Crop stress classification: why perfect F1 can mislead

**Audit the shortcut behind a perfect crop-stress classification score.**

[![Synthetic data](https://img.shields.io/badge/data-synthetic-E8792A?style=flat)](#data)
[![Python](https://img.shields.io/badge/language-Python-2563EB?style=flat)](requirements.txt)
[![License: MIT](https://img.shields.io/github/license/tosumitdhaka/crop-health-stress-ml?style=flat&color=16A34A)](LICENSE)

[![GitHub Stars](https://img.shields.io/github/stars/tosumitdhaka/crop-health-stress-ml?style=flat&logo=github&color=F59E0B)](https://github.com/tosumitdhaka/crop-health-stress-ml/stargazers)

**[1,200 synthetic rows](reports/metrics.json)** · **[3 features reproduce every label](#check-the-labels-yourself)**

[Report](reports/capstone_report.md) · [Notebook](notebooks/capstone.ipynb) · [Results](#results) · [Reproduce](#reproduce-the-analysis)

</div>

A logistic regression model classified all 240 test rows correctly (F1 = 1.00). The catch?
**Three input features reproduce every label in this synthetic dataset.**
This capstone shows how to spot that shortcut, measure its effect and explain what the model learned.
The result tells us how well the model recovered a labelling rule, not how accurately it detects stress in real crops.

![Out-of-fold errors cluster near the synthetic label boundary](reports/figures/error_analysis.png)

The final model made four errors in out-of-fold predictions on the training set.
All four were close to the rule's cutoff.

## Check the labels yourself

From the repository root, run this in Python 3. It reads only the [course CSV](data/raw/crop_multispectral.csv).
No third-party packages, model files or training required.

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
matches = sum(
    (i < k) == (row["crop_health_label"] == "Stressed")
    for i, row in enumerate(ranked)
)
print(matches, "/", len(rows))  # 1200 / 1200
```

The 420 lowest scores match the 420 rows labelled *Stressed*. This is a diagnostic on the whole dataset,
not a trained classifier or an independent test of predictive performance.

## How much do those three inputs matter?

With the same untuned logistic regression and stratified five-fold cross-validation on the 960 training rows:

| Input features | Mean F1 ± standard deviation |
|---|---:|
| All 13 | 0.9685 ± 0.0127 |
| Without `ndvi_mean`, `canopy_density` and `moisture_index` | 0.7590 ± 0.0506 |

Even after removing the three columns, several remaining indices strongly correlate with `ndvi_mean`.
The [ablation](src/train.py#L387-L405) measures the effect of removing those inputs, not performance on a new field.

## Data

This Masai School × IIT Roorkee (iHUB DivyaSampark) capstone, *AI-Based Crop Health Monitoring Using Drone
Multispectral Data*, uses the course spreadsheet *Synthetic Multispectral Crops Data*. Each row represents a
simulated observation in a 20 × 20 grid. The task is to predict `crop_health_label` (Healthy / Stressed)
from vegetation and canopy features, then aggregate predictions by grid cell.

| Dataset property | Value |
|---|---|
| Rows × columns | 1,200 × 16 (13 spectral/canopy features, `grid_x`, `grid_y`, label) |
| Class balance | Healthy 780 (65%), Stressed 420 (35%) |
| Missing values / duplicate rows / IQR outliers | 0 / 0 / 0 |
| Grid | 20 × 20; 379 cells occupied, 21 empty; 1–11 observations per cell (mean 3.17) |
| Oddities | 52 `ndvi_max` and 4 `evi` values > 1; NIR reflectance uncorrelated with NDVI (r = 0.003) |

## Method

[Training code](src/train.py) · [Model metadata](models/model_meta.json) · Random seed: 42

1. Stratified 80/20 train/test split first (960 / 240 rows, 35% stressed in both).
2. Estimate feature correlations and fit a candidate rule on the training set. Separately, [check the fixed rule](src/train.py#L113-L129) on all 1,200 rows.
3. Each model is a scikit-learn `Pipeline`: feature selection → median imputation → standard scaling → classifier,
   so preprocessing is fit on training folds only. `grid_x` and `grid_y` are not model inputs.
4. Baselines (majority-class dummy, logistic regression), then logistic regression, random forest, XGBoost,
   LightGBM and RBF-SVM, compared with stratified 5-fold CV.
5. `RandomizedSearchCV` (40 candidates) on the top two models, refit on log-loss because ROC-AUC saturates at 1.000.
6. Error analysis on out-of-fold training predictions led to one change (dropping near-duplicate features),
   which was re-validated with the same CV.
7. Decision threshold = the one that maximises F2 (prioritising recall over precision) on out-of-fold training predictions.
8. Final fit on all training rows, then one evaluation on the test set.
9. SHAP (linear explainer) and permutation importance (ROC-AUC drop, 30 repeats) on the test set.
10. Out-of-fold probabilities for all 1,200 rows are averaged per grid cell for the heatmap, with severity tiers
    and Moran's I for spatial clustering.
11. MLflow logs every run (params, metrics, artifacts) to `mlflow.db` + `mlruns/`.

## Results

### Cross-validation (training set, stratified 5-fold, threshold 0.5)

| Model | F1 (mean ± std) | ROC-AUC (mean ± std) |
|---|---|---|
| Dummy (majority class) | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 |
| Logistic regression (baseline) | 0.9685 ± 0.0127 | 0.9987 ± 0.0009 |
| RBF SVM | 0.9510 ± 0.0117 | 0.9959 ± 0.0016 |
| XGBoost | 0.9361 ± 0.0176 | 0.9941 ± 0.0033 |
| LightGBM | 0.9250 ± 0.0135 | 0.9934 ± 0.0027 |
| Random forest | 0.8920 ± 0.0288 | 0.9819 ± 0.0064 |
| **Tuned logistic regression** (L1, C = 13.92, balanced) | 0.9912 ± 0.0071 | 1.0000 ± 0.0000 |
| Tuned RBF SVM (C = 48.70, γ = 0.0191, balanced) | 0.9777 ± 0.0104 | 0.9990 ± 0.0009 |
| **Tuned LR after error-analysis change** (8 features) | **0.9941 ± 0.0055** | **1.0000 ± 0.0000** |

### Test set (240 rows; final model threshold 0.47)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN / FP / FN / TP |
|---|---|---|---|---|---|---|
| **Final: tuned LR, 8 features** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 156 / 0 / 0 / 84 |
| Baseline LR (untuned, 13 features, thr 0.5) | 0.9708 | 0.9753 | 0.9405 | 0.9576 | 0.9981 | 154 / 2 / 5 / 79 |
| Dummy (majority) | 0.6500 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 156 / 0 / 84 / 0 |

Gain over the baseline LR on test: F1 +0.0424, recall +0.0595 (5 missed stressed rows → 0), ROC-AUC +0.0019.
Tuning gain in CV (same model): F1 +0.0227, ROC-AUC +0.0013.

**Top features (mean |SHAP|, log-odds):** ndvi_mean 42.76, canopy_density 23.80, moisture_index 19.62.
Permutation importance gives the same order (ROC-AUC drop 0.351 / 0.114 / 0.069). All other features are
below 0.31 |SHAP| and 0.0 permutation importance.

**Error analysis.** The tuned LR made 6 out-of-fold errors (5 FP, 1 FN). All six lie within 0.0027 of the
decision boundary on the composite score, versus a median distance of 0.095.
Dropping the five NDVI-family near-duplicates (r 0.963–0.981 with `ndvi_mean`) cut errors to 4 (4 FP, 0 FN):
CV F1 went from 0.9912 to 0.9941 and log-loss from 0.0150 to 0.0122.

**Spatial.** 379 cells mapped. Severity: Low 145, Moderate 127, High 67, Critical 40. The predicted and observed
cell stress rates correlate at r = 0.9942. Moran's I = −0.0075 (p = 0.543), giving no evidence of spatial clustering.

**Robustness.** Spatial-block CV (5×5-cell blocks) gives F1 0.9927 ± 0.0080. In a separate stratified
cross-validation run, the untuned logistic model without the three rule features scored F1 0.7590 ± 0.0506
and ROC-AUC 0.8992 ± 0.0208.

Figures are in [reports/figures/](reports/figures/): `stress_heatmap.png`, `severity_map.png`, `shap_summary.png`,
`permutation_importance.png`, `confusion_matrix.png`, `roc_curve.png`, `pr_curve.png`, `threshold_selection.png`,
`error_analysis.png`, `cv_comparison.png`, `correlation_heatmap.png`, `feature_distributions.png`, `class_balance.png`.

The [course report](reports/capstone_report.md) and [metrics](reports/metrics.json) document the reported run.

## Repository layout

```
data/raw/                 dataset (CSV)
notebooks/capstone.ipynb  full analysis, executed top to bottom with outputs
src/                      config, data, features, models, train (pipeline), predict, plots
app/main.py               FastAPI service (/health, /predict)
models/                   saved pipeline (joblib) + metadata (features, threshold, tiers)
reports/                  metrics.json, CSVs, figures, course report, mlflow_runs.csv
tests/                    pytest: API and pipeline tests
mlflow.db, mlruns/        MLflow tracking store
Dockerfile                API container
```

## Reproduce the analysis

The [recorded metrics](reports/metrics.json) and [exported runs](reports/mlflow_runs.csv) are readable without
installing anything. For a full rerun, use Python 3.13 and a **fresh, disposable checkout**. Training writes to
`models/` and `reports/`. The committed MLflow database points to absolute paths on the original machine.
In the fresh checkout only, move that snapshot aside so MLflow can create a local store.

```bash
# From the repository root, in Bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir original-mlflow
mv mlflow.db mlruns original-mlflow/
python -m src.train
python -m pytest -q
```

Optionally, execute the notebook into a separate file or browse the local MLflow runs:

```bash
jupyter nbconvert --to notebook --execute --output capstone-rerun.ipynb notebooks/capstone.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://127.0.0.1:5000
```

## Try the local API

Start the service from the activated environment, **or** use Docker:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
docker build -t crop-stress-api .
docker run --rm -p 127.0.0.1:8000:8000 crop-stress-api
```

In another terminal, check `curl http://127.0.0.1:8000/health`. Save the following two sample observations
as `request.json` in your working directory:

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

Response recorded from the Docker container:

```json
{
  "model": "logreg",
  "predictions": [
    {"grid_x": 16, "grid_y": 14, "stress_probability": 0.0, "predicted_label": "Healthy",
     "threshold": 0.47, "severity": "Low"},
    {"grid_x": 12, "grid_y": 0, "stress_probability": 1.0, "predicted_label": "Stressed",
     "threshold": 0.47, "severity": "Critical"}
  ]
}
```

Probabilities are rounded to 4 decimals. Rows far from the boundary come out at 0.0 and 1.0 because the classes
are linearly separable.

## Limitations

* **The label is a formula of three inputs**, so test F1 = 1.0 means the model recovered the rule. It is not
  evidence of field accuracy. The ablation still uses the same synthetic population.
* Some synthetic indices fall outside their physical range, and NIR and NDVI are nearly uncorrelated.
  We found no evidence of spatial clustering in stress labels.
* There is one simulated field and one date, with no crop type, growth stage, weather, soil or temporal information.
* There are few observations per grid cell (mean 3.17), so cell-level estimates are noisy and 21 cells are empty.

Field validation would require independently observed labels, physically consistent measurements and
evaluation on separate fields and dates. The grid maps here illustrate aggregation only.
