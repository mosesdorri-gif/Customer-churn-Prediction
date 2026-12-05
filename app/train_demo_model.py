"""Train a model bundle for the Streamlit app without running the whole notebook.

The notebook's export cell (section 15) is the main way to produce `models/churn_model.joblib` from the
real data. This script is for when you only want the app running: it repeats the notebook's feature
engineering, split and threshold tuning for one model, with fixed hyperparameters taken from the
notebook's grid (no search).

    python train_demo_model.py --synthetic                 # generate synthetic data, train on it
    python train_demo_model.py --data bank_churn_dataset.csv
    python train_demo_model.py --data bank_churn_dataset.csv --model lr
"""
import argparse
import os
import subprocess
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_features import CAT_COLS, engineer, make_bundle

HERE = os.path.dirname(os.path.abspath(__file__))


def catboost_model(seed):
    from catboost import CatBoostClassifier
    # stand-in for the notebook's CatBoostSK: same params, early stopping done by hand in fit_catboost()
    return CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.05, l2_leaf_reg=3, cat_features=CAT_COLS,
                              random_seed=seed, verbose=0, allow_writing_files=False, thread_count=-1)


def fit_catboost(X, y, seed):
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    m = catboost_model(seed)
    m.fit(X_fit, y_fit, eval_set=(X_val, y_val), early_stopping_rounds=50, use_best_model=True)
    return m


def lr_model(num_cols):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, drop="if_binary",
                              sparse_output=False), CAT_COLS)])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=0.1, max_iter=2000))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to bank_churn_dataset.csv")
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic data with the same schema")
    ap.add_argument("--model", choices=["catboost", "lr"], default="catboost")
    ap.add_argument("--out", default=os.path.join(HERE, "models", "churn_model.joblib"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if not a.data and not a.synthetic:
        ap.error("give --data PATH or --synthetic")

    path = a.data
    if a.synthetic:
        path = os.path.join(tempfile.mkdtemp(), "synthetic_churn.csv")
        subprocess.run([sys.executable, os.path.join(HERE, "make_synthetic_churn_data.py"), path], check=True)
    df = pd.read_csv(path).drop(columns="id", errors="ignore")
    df["exit"] = df["exit"].astype(int)

    data = engineer(df)
    X, y = data.drop(columns="exit"), data["exit"]
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=a.seed)

    cv = StratifiedKFold(3, shuffle=True, random_state=a.seed)
    if a.model == "catboost":
        name = "CatBoost"
        oof = np.zeros(len(y_train))
        for tr, te in cv.split(X_train, y_train):
            oof[te] = fit_catboost(X_train.iloc[tr], y_train.iloc[tr], a.seed).predict_proba(X_train.iloc[te])[:, 1]
        model = fit_catboost(X_train, y_train, a.seed)
        importance = dict(zip(X_train.columns, model.get_feature_importance()))
    else:
        name = "Logistic Regression"
        oof = cross_val_predict(lr_model(num_cols), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        model = lr_model(num_cols).fit(X_train, y_train)
        importance = None

    # F1-optimal threshold on out-of-fold training predictions (same rule as notebook section 9)
    p, r, t = precision_recall_curve(y_train, oof)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    threshold = float(t[np.argmax(f1[:-1])])

    test_proba = model.predict_proba(X_test)[:, 1]
    bundle = make_bundle(model, name, threshold, df, X_train, y_test, test_proba, CAT_COLS,
                         trained_on="synthetic" if a.synthetic else "real", global_importance=importance)
    bundle["source"] = "train_demo_model.py"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    joblib.dump(bundle, a.out, compress=3)
    print(f"{name}: test ROC-AUC {roc_auc_score(y_test, test_proba):.4f}, threshold {threshold:.3f}")
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
