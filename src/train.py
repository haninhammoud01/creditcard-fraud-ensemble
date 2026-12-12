"""Train and evaluate fraud-detection models.

The scaler is fitted on the training split only (no leakage).
Use --fast for a quick smoke test on a 50k-row subsample.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
DATA = Path("data/raw/creditcard_2023.csv")
MODELS = Path("models/v2")
REPORTS = Path("reports")

PARAM_GRID = {
    "n_estimators": [200, 300, 500],
    "max_depth": [6, 8, 10, 12],
    "learning_rate": [0.05, 0.1, 0.2],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
}


def load(fast):
    df = pd.read_csv(DATA).drop(columns=["id"])
    if fast:
        df = df.sample(50_000, random_state=SEED)
    return df.drop(columns=["Class"]), df["Class"]


def evaluate(name, model, X, y):
    pred = model.predict(X)
    # Hard voting has no probabilities, so its AUROC is computed from labels.
    score = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else pred
    return {
        "Model": name,
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "AUROC": roc_auc_score(y, score),
    }


def main(fast):
    MODELS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)

    X, y = load(fast)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    scaler = StandardScaler().set_output(transform="pandas").fit(X_tr)
    X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)

    xgb = XGBClassifier(tree_method="hist", eval_metric="logloss",
                        n_jobs=-1, random_state=SEED)
    search = RandomizedSearchCV(xgb, PARAM_GRID, n_iter=3 if fast else 20, cv=3,
                                scoring="f1", random_state=SEED, verbose=2)
    search.fit(X_tr, y_tr)
    print("Best params:", search.best_params_)

    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    models = {
        "Logistic Regression": lr,
        "Random Forest": rf,
        "XGBoost (Default)": XGBClassifier(tree_method="hist", eval_metric="logloss",
                                           n_jobs=-1, random_state=SEED),
        "XGBoost (Tuned)": search.best_estimator_,
    }
    members = [("lr", lr), ("rf", rf), ("xgb", search.best_estimator_)]
    models["Hard Voting"] = VotingClassifier(members, voting="hard")
    models["Soft Voting"] = VotingClassifier(members, voting="soft")

    rows = []
    for name, model in models.items():
        if name != "XGBoost (Tuned)":  # already fitted by the search
            model.fit(X_tr, y_tr)
        rows.append(evaluate(name, model, X_te, y_te))
        print(rows[-1])

    suffix = "_fast" if fast else ""
    metrics = pd.DataFrame(rows).set_index("Model").round(4)
    metrics.to_csv(REPORTS / f"metrics_v2{suffix}.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, name in zip(axes, ["XGBoost (Tuned)", "Hard Voting", "Soft Voting"]):
        ConfusionMatrixDisplay.from_estimator(
            models[name], X_te, y_te, display_labels=["Normal", "Fraud"],
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / f"confusion_matrix_v2{suffix}.png", dpi=150)

    search.best_estimator_.save_model(MODELS / f"xgb_tuned{suffix}.ubj")
    with open(MODELS / f"scaler{suffix}.json", "w") as f:
        json.dump({"features": list(scaler.feature_names_in_),
                   "mean": scaler.mean_.tolist(),
                   "scale": scaler.scale_.tolist()}, f, indent=2)
    with open(MODELS / f"best_params{suffix}.json", "w") as f:
        json.dump(search.best_params_, f, indent=2)

    print("\n", metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true", help="smoke test on 50k rows")
    main(p.parse_args().fast)
    
