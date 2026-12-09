# Credit Card Fraud Detection

Ensemble learning (Hard / Soft Voting) vs. single models on the *Credit Card Fraud Detection Dataset 2023*.

## Results

Test set: 113,726 samples (stratified 80:20 split).

| Model | Accuracy | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9649 | 0.9770 | 0.9523 | 0.9645 | 0.9935 |
| Random Forest | 0.9939 | 0.9989 | 0.9889 | 0.9939 | 0.9999 |
| XGBoost | 0.9977 | 0.9971 | 0.9984 | 0.9977 | 0.9999 |
| **XGBoost (tuned)** | **0.9998** | **0.9996** | **1.0000** | **0.9998** | **1.0000** |
| Hard Voting | 0.9944 | 0.9989 | 0.9899 | 0.9944 | 0.9999 |
| Soft Voting | 0.9964 | 0.9991 | 0.9937 | 0.9964 | 0.9999 |

![Model comparison](reports/figures/comparison.png)

## Notes

- The dataset is synthetic and balanced, so near-perfect scores are expected and will not carry over to real, imbalanced fraud data.
- The scaler was fitted before the train/test split (minor leakage). A corrected evaluation is on the roadmap.
- The reference paper (Mim et al., 2024) used an imbalanced dataset, so its numbers are not directly comparable.

## Data

Not included (~150 MB). Download from Kaggle and place it at `data/raw/creditcard_2023.csv`.

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Roadmap

- [ ] Training code in `src/`
- [ ] Fix scaler leakage and re-evaluate
- [ ] Interactive demo (Shiny / NiceGUI)
- [ ] H2O AutoML benchmark
- [ ] Rust / WASM inference
