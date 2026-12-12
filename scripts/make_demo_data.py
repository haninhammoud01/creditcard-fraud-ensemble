"""Create demo data: model scores on the test split + a small transaction sample."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

SEED = 42
df = pd.read_csv("data/raw/creditcard_2023.csv").drop(columns=["id"])
X, y = df.drop(columns=["Class"]), df["Class"]
_, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

sc = json.loads(Path("models/v2/scaler.json").read_text())
feats = sc["features"]
Z = (X_te[feats].to_numpy() - np.array(sc["mean"])) / np.array(sc["scale"])

model = XGBClassifier()
model.load_model("models/v2/xgb_tuned.ubj")
score = model.predict_proba(pd.DataFrame(Z, columns=feats))[:, 1]

print("Sanity check (expect ~0.9998 accuracy, ~1.0 AUROC):")
print("  accuracy:", round(accuracy_score(y_te, score >= 0.5), 4))
print("  AUROC   :", round(roc_auc_score(y_te, score), 5))

out = Path("app/data")
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"y": y_te.to_numpy(), "score": score.round(5)}).to_csv(
    out / "test_scores.csv", index=False)

te = X_te.assign(Class=y_te)
sample = pd.concat([te[te["Class"] == c].sample(100, random_state=SEED) for c in (0, 1)])
sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True).round(5)
sample.to_csv(out / "sample.csv", index=False)
print("Saved", len(sample), "sample rows and", len(score), "test scores")
