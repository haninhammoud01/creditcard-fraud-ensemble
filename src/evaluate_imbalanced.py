"""Evaluate models under realistic class imbalance.

Models are trained on the balanced dataset. Validation and test sets are
resampled to ~0.173% fraud, repeated over several seeds. Reports PR-AUC and
precision/recall at the default 0.5 threshold and at an F1-optimal threshold
chosen on the validation set.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
PREVALENCE = 0.00173
N_REPEATS = 10
DATA = Path("data/raw/creditcard_2023.csv")
PARAMS = Path("models/v2/best_params.json")
REPORTS = Path("reports")


def imbalanced_idx(y, prevalence, rng):
    """Keep all negatives, subsample positives to reach the target prevalence."""
    neg = np.flatnonzero(y == 0)
    pos = np.flatnonzero(y == 1)
    n_pos = max(1, round(len(neg) * prevalence / (1 - prevalence)))
    return np.concatenate([neg, rng.choice(pos, n_pos, replace=False)])


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return t[np.argmax(f1)]


def main():
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA).drop(columns=["id"])
    X, y = df.drop(columns=["Class"]), df["Class"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED)

    scaler = StandardScaler().set_output(transform="pandas").fit(X_fit)
    X_fit, X_val, X_te = (scaler.transform(a) for a in (X_fit, X_val, X_te))

    params = json.loads(PARAMS.read_text())
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
        "XGBoost (Tuned)": XGBClassifier(**params, tree_method="hist", eval_metric="logloss",
                                         n_jobs=-1, random_state=SEED),
    }
    val_s, te_s = {}, {}
    for name, m in models.items():
        print("Fitting", name, flush=True)
        m.fit(X_fit, y_fit)
        val_s[name] = m.predict_proba(X_val)[:, 1]
        te_s[name] = m.predict_proba(X_te)[:, 1]
    val_s["Soft Voting"] = np.mean([val_s[n] for n in models], axis=0)
    te_s["Soft Voting"] = np.mean([te_s[n] for n in models], axis=0)

    y_val, y_te = y_val.to_numpy(), y_te.to_numpy()
    rows = []
    for seed in range(N_REPEATS):
        rng = np.random.default_rng(seed)
        iv = imbalanced_idx(y_val, PREVALENCE, rng)
        it = imbalanced_idx(y_te, PREVALENCE, rng)
        for name in val_s:
            thr = best_threshold(y_val[iv], val_s[name][iv])
            s, t = te_s[name][it], y_te[it]
            row = {"Model": name,
                   "PR-AUC": average_precision_score(t, s),
                   "ROC-AUC": roc_auc_score(t, s)}
            for tag, th in (("@0.5", 0.5), ("@tuned", thr)):
                pred = s >= th
                row[f"Precision {tag}"] = precision_score(t, pred, zero_division=0)
                row[f"Recall {tag}"] = recall_score(t, pred, zero_division=0)
                row[f"F1 {tag}"] = f1_score(t, pred, zero_division=0)
            rows.append(row)

    g = pd.DataFrame(rows).groupby("Model")
    out = g.mean().round(4).join(g.std().round(4).add_suffix(" std"))
    out = out.reindex(list(val_s))
    out.to_csv(REPORTS / "metrics_imbalanced.csv")

    it = imbalanced_idx(y_te, PREVALENCE, np.random.default_rng(0))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in te_s.items():
        p, r, _ = precision_recall_curve(y_te[it], s[it])
        ax.plot(r, p, label=name)
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
           title=f"Precision-Recall at {PREVALENCE:.3%} fraud")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "pr_curve_imbalanced.png", dpi=150)

    cols = ["PR-AUC", "Precision @0.5", "Recall @0.5",
            "Precision @tuned", "Recall @tuned", "F1 @tuned"]
    print("\n", out[cols])


if __name__ == "__main__":
    main()
