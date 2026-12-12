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
- [ ] Realistic evaluation on imbalanced data (PR-AUC, threshold tuning)
- [ ] Interactive demo (Shiny / NiceGUI)
- [ ] H2O AutoML benchmark
- [ ] Rust / WASM inference
