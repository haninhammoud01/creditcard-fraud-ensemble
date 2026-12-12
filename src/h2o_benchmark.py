"""Benchmark H2O AutoML against the tuned XGBoost (same split as train.py)."""
import argparse
from pathlib import Path

import h2o
import numpy as np
import pandas as pd
from h2o.automl import H2OAutoML
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from evaluate_imbalanced import N_REPEATS, PREVALENCE, imbalanced_idx

SEED = 42
DATA = Path("data/raw/creditcard_2023.csv")
REPORTS = Path("reports")


def metrics(y, s, thr=0.5):
    pred = (s >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, s),
        "PR-AUC": average_precision_score(y, s),
    }


def main(minutes):
    df = pd.read_csv(DATA).drop(columns=["id"])
    X, y = df.drop(columns=["Class"]), df["Class"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    h2o.init(max_mem_size="4G")
    train = h2o.H2OFrame(pd.concat([X_tr, y_tr], axis=1))
    test = h2o.H2OFrame(X_te)
    train["Class"] = train["Class"].asfactor()

    aml = H2OAutoML(max_runtime_secs=int(minutes * 60), nfolds=3, seed=SEED,
                    sort_metric="AUCPR", exclude_algos=["DeepLearning"])
    aml.train(y="Class", training_frame=train)

    lb = aml.leaderboard.as_data_frame()
    lb.head(10).to_csv(REPORTS / "h2o_leaderboard.csv", index=False)
    print(lb.head(10))

    leader = aml.leader
    s = leader.predict(test).as_data_frame()["p1"].to_numpy()
    y_arr = y_te.to_numpy()

    rows = [{"Setting": "Balanced test", **metrics(y_arr, s)}]
    idxs = [imbalanced_idx(y_arr, PREVALENCE, np.random.default_rng(i))
            for i in range(N_REPEATS)]
    imb = pd.DataFrame([metrics(y_arr[i], s[i]) for i in idxs]).mean().to_dict()
    rows.append({"Setting": f"Imbalanced ({PREVALENCE:.3%}), mean of {N_REPEATS}", **imb})

    out = pd.DataFrame(rows).round(4)
    out.insert(1, "Leader", leader.model_id)
    out.to_csv(REPORTS / "metrics_h2o.csv", index=False)
    print(out.to_string(index=False))
    h2o.cluster().shutdown(prompt=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=15)
    main(p.parse_args().minutes)
