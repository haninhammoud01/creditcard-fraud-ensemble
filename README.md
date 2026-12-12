# Credit Card Fraud Detection

Ensemble learning (Hard / Soft Voting) vs. single models on the *Credit Card Fraud Detection Dataset 2023*.

## Results

Stratified 80:20 split, 113,726 test samples. Scaler fitted on the training split only.

| Model | Accuracy | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9650 | 0.9772 | 0.9522 | 0.9645 | 0.9935 |
| Random Forest | 0.9998 | 0.9997 | 1.0000 | 0.9998 | 1.0000 |
| XGBoost (default) | 0.9997 | 0.9993 | 1.0000 | 0.9997 | 1.0000 |
| XGBoost (tuned) | 0.9998 | 0.9996 | 1.0000 | 0.9998 | 1.0000 |
| Hard Voting | 0.9998 | 0.9996 | 1.0000 | 0.9998 | 0.9998* |
| Soft Voting | 0.9998 | 0.9995 | 1.0000 | 0.9998 | 1.0000 |

\*Hard voting has no probabilities, so its AUROC is computed from class labels.

![Confusion matrices](reports/figures/confusion_matrix_v2.png)

## Findings

- All tree-based models reach recall 1.0 and F1 ≈ 0.9998. Tuning and voting add almost nothing over a default XGBoost or Random Forest on this dataset.
- An earlier version (`reports/metrics_v1.csv`) fitted the scaler before the split. Fixing that leak did not lower the scores, so the leak was not what made them high.
- The dataset is synthetic, balanced and easily separable. These scores will not carry over to real, heavily imbalanced fraud data.
- The reference paper (Mim et al., 2024) used an imbalanced dataset, so its numbers are not comparable.

## Realistic imbalance (0.173% fraud)

Models trained on the balanced data, validated and tested on sets resampled to 0.173% fraud (10 seeds, mean). "Tuned" threshold = F1-optimal on a validation set.

| Model | PR-AUC | Precision @0.5 | Recall @0.5 | Precision @tuned | Recall @tuned |
|---|---|---|---|---|---|
| Logistic Regression | 0.728 | 0.070 | 0.963 | 0.815 | 0.812 |
| Random Forest | 0.978 | 0.818 | 1.000 | 0.957 | 0.992 |
| XGBoost (tuned) | 0.992 | 0.792 | 1.000 | 0.967 | 0.987 |
| Soft Voting | 0.983 | 0.786 | 1.000 | 0.814 | 0.989 |

- At the default 0.5 threshold, precision drops to ~0.8 even for the best models. Threshold tuning recovers ~0.97 precision.
- Soft voting is worse than XGBoost alone: the weak Logistic Regression drags the average down.
- H2O AutoML (15 min, no XGBoost on Windows, stacked-ensemble leader) matches tuned XGBoost: PR-AUC 0.987, precision @0.5 0.805. It was trained on 80% of the data versus 64% above, so the comparison is rough (`reports/metrics_h2o.csv`).

## Demo

    shiny run app/app.py

Live demo (runs entirely in the browser): https://haninhammoud01.github.io/creditcard-fraud-ensemble/

Two tabs: single-transaction prediction (what-if slider on V14, TreeSHAP feature contributions) and an imbalance simulator (decision threshold x fraud prevalence).
## Usage

Download the dataset from Kaggle (~150 MB, not included) and place it at `data/raw/creditcard_2023.csv`.

```bash
python -m venv .venv
pip install -r requirements.txt
python src/train.py          # add --fast for a 50k-row smoke test
```

Outputs: `reports/metrics_v2.csv`, `reports/figures/`, `models/v2/`.

## Roadmap

- [x] Training pipeline in `src/`
- [x] Fix scaler leakage and re-evaluate
- [x] Realistic evaluation on imbalanced data (PR-AUC, threshold tuning)
- [x] Interactive demo (Shiny for Python)
- [x] H2O AutoML benchmark
- [x] Deploy demo (GitHub Pages, Shinylive)
- [ ] Rust / WASM inference

