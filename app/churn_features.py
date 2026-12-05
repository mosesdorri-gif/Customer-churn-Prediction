"""Feature engineering, model bundle format and per-customer explanations for the churn demo app.

`engineer()` must stay identical to the one in ML_P_1_improved.ipynb (section 4), except that the
snapshot date is passed in: a single customer typed into the app has no "latest date" to compare with.
`build_schema()` and `make_bundle()` are copied verbatim into the notebook's export cell.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BUNDLE_VERSION = 1
CAT_COLS = ["gender", "occupation", "origin_province", "district", "customer_segment",
            "loyalty_level", "digital_behavior", "risk_segment"]
SUSPECT = ["risk_score", "risk_segment", "cluster_group"]
RAW_NUMERIC = ["credit_sco", "age", "balance", "monthly_ir", "tenure_ye", "married", "nums_card",
               "nums_service", "last_transaction_month", "engagement_score", "risk_score", "cluster_group"]
RAW_CATEGORICAL = ["gender", "occupation", "origin_province", "customer_segment", "loyalty_level",
                   "digital_behavior", "risk_segment"]

# Friendly names for the engineered features shown in the "what drives this" chart
FEATURE_LABELS = {
    "credit_sco": "Credit score", "gender": "Gender", "age": "Age", "occupation": "Occupation",
    "origin_province": "Home province", "tenure_ye": "Tenure (years)", "married": "Marital status code",
    "nums_card": "Number of cards", "nums_service": "Number of services", "active_member": "Active member",
    "customer_segment": "Customer segment", "engagement_score": "Engagement score",
    "loyalty_level": "Loyalty level", "digital_behavior": "Digital behaviour", "risk_score": "Risk score",
    "risk_segment": "Risk segment", "cluster_group": "Cluster group",
    "account_age_days": "Account age", "days_since_active": "Days since last active",
    "created_year": "Year account opened", "created_month": "Month account opened", "district": "District",
    "log_balance": "Balance", "log_income": "Monthly income", "log_last_txn": "Last transaction amount",
    "has_recent_txn": "Had a transaction this month", "balance_to_income": "Balance ÷ income",
}


def engineer(d: pd.DataFrame, ref=None) -> pd.DataFrame:
    """Raw columns -> model features. `ref` is the snapshot date; None = latest last_active_date (notebook behaviour)."""
    d = d.copy()
    created = pd.to_datetime(d["created_date"], dayfirst=True)
    last_active = pd.to_datetime(d["last_active_date"], dayfirst=True)
    ref = last_active.max() if ref is None else pd.Timestamp(ref)
    d["account_age_days"] = (ref - created).dt.days
    d["days_since_active"] = (ref - last_active).dt.days
    d["created_year"] = created.dt.year
    d["created_month"] = created.dt.month
    d["district"] = d["address"].str.extract(r"\(([^)]+)\)\s*$", expand=False).fillna("unknown")
    d["log_balance"] = np.log1p(d["balance"])
    d["log_income"] = np.log1p(d["monthly_ir"])
    d["log_last_txn"] = np.log1p(d["last_transaction_month"])
    d["has_recent_txn"] = (d["last_transaction_month"] > 0).astype(int)
    d["balance_to_income"] = d["balance"] / d["monthly_ir"].clip(lower=1)
    d["active_member"] = d["active_member"].astype(int)
    d = d.drop(columns=["full_name", "address", "created_date", "last_active_date",
                        "balance", "monthly_ir", "last_transaction_month"], errors="ignore")
    for c in CAT_COLS:
        if c in d.columns:
            d[c] = d[c].astype(str)
    return d


# ---------------------------------------------------------------- export (also pasted into the notebook)
def build_schema(df_raw):
    """Aggregate statistics the app needs to build its inputs. No individual customer rows are stored."""
    import numpy as np
    import pandas as pd
    created = pd.to_datetime(df_raw["created_date"], dayfirst=True)
    last_active = pd.to_datetime(df_raw["last_active_date"], dayfirst=True)
    numeric = {}
    for c in ["credit_sco", "age", "balance", "monthly_ir", "tenure_ye", "married", "nums_card", "nums_service",
              "last_transaction_month", "engagement_score", "risk_score", "cluster_group"]:
        s = pd.to_numeric(df_raw[c], errors="coerce").dropna()
        q = s.quantile([0.01, 0.1, 0.5, 0.9, 0.99])
        numeric[c] = {"min": float(s.min()), "max": float(s.max()), "q01": float(q[0.01]), "q10": float(q[0.1]),
                      "q50": float(q[0.5]), "q90": float(q[0.9]), "q99": float(q[0.99]),
                      "is_int": bool((s % 1 == 0).all()),
                      "positive_q50": float(s[s > 0].median()) if (s > 0).any() else 0.0,
                      "share_zero": float((s == 0).mean())}
    cats = {c: df_raw[c].astype(str).value_counts().index.tolist()
            for c in ["gender", "occupation", "origin_province", "customer_segment", "loyalty_level",
                      "digital_behavior", "risk_segment"]}
    district = df_raw["address"].str.extract(r"\(([^)]+)\)\s*$", expand=False).fillna("unknown")
    cats["district"] = district.value_counts().index.tolist()
    # risk_segment looks like a binned risk_score; if the bins don't overlap the app derives it automatically
    rs = df_raw.groupby(df_raw["risk_segment"].astype(str))["risk_score"].agg(["min", "max"]).sort_values("min")
    separable = bool((rs["min"].iloc[1:].values >= rs["max"].iloc[:-1].values).all())
    return {
        "numeric": numeric, "categorical": cats,
        "active_member_share": float(df_raw["active_member"].astype(int).mean()),
        "dates": {"created_min": str(created.min().date()), "created_max": str(created.max().date()),
                  "last_active_min": str(last_active.min().date()), "snapshot": str(last_active.max().date()),
                  "created_q50": str(created.quantile(0.5).date()), "last_active_q50": str(last_active.quantile(0.5).date()),
                  "created_q10": str(created.quantile(0.1).date()), "created_q90": str(created.quantile(0.9).date()),
                  "last_active_q10": str(last_active.quantile(0.1).date())},
        "risk_segment_ranges": {k: [float(v["min"]), float(v["max"])] for k, v in rs.iterrows()} if separable else None,
        "churn_rate": float(df_raw["exit"].astype(int).mean()),
        "n_rows": int(len(df_raw)),
    }


def make_bundle(model, model_name, threshold, df_raw, X_train, y_test, test_proba, cat_cols, trained_on,
                global_importance=None):
    """Everything the Streamlit app loads: fitted model, tuned threshold, input ranges and headline metrics."""
    import datetime
    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score, f1_score)
    if hasattr(model, "model_") and type(model).__name__ == "CatBoostSK":
        model = model.model_                     # save the plain CatBoostClassifier: it unpickles without the wrapper class
    pred = (np.asarray(test_proba) >= threshold).astype(int)
    metrics = {"ROC-AUC": roc_auc_score(y_test, test_proba), "PR-AUC": average_precision_score(y_test, test_proba),
               "Precision": precision_score(y_test, pred), "Recall": recall_score(y_test, pred),
               "F1": f1_score(y_test, pred), "test rows": len(y_test)}
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    typical = {c: float(X_train[c].median()) for c in num_cols}
    typical.update({c: str(X_train[c].mode().iloc[0]) for c in cat_cols})
    linear_background = None
    clf = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(model, "steps") and hasattr(clf, "coef_"):
        Z = model[:-1].transform(X_train)
        linear_background = np.asarray(Z.mean(axis=0)).ravel()   # mean design row: contributions are relative to it
    try:
        import catboost
        cb_version = catboost.__version__
    except ImportError:
        cb_version = None
    schema = build_schema(df_raw)
    return {
        "bundle_version": 1, "model": model, "model_name": model_name, "threshold": float(threshold),
        "feature_columns": list(X_train.columns), "cat_cols": list(cat_cols),
        "snapshot_date": schema["dates"]["snapshot"], "schema": schema,
        "metrics": {k: float(v) for k, v in metrics.items()}, "typical_features": typical,
        "global_importance": {k: float(v) for k, v in (global_importance or {}).items()},
        "linear_background": linear_background, "trained_on": trained_on,
        "suspect_features": ["risk_score", "risk_segment", "cluster_group"],
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "catboost": cb_version},
    }


# ---------------------------------------------------------------- app-side helpers
def to_model_frame(raw_row: dict, bundle) -> pd.DataFrame:
    """One customer's raw inputs -> a 1-row frame in the exact column order the model was trained on."""
    X = engineer(pd.DataFrame([raw_row]), ref=bundle["snapshot_date"])
    return X[bundle["feature_columns"]]


def predict_proba(bundle, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(bundle["model"].predict_proba(X))[:, 1]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def explain(bundle, X: pd.DataFrame):
    """Per-feature contributions for one customer, in log-odds. Returns (Series sorted by |effect|, method label).

    CatBoost: exact SHAP values (built into CatBoost). Logistic regression: coefficient × (value − average).
    Anything else: how much the log-odds move when that feature is reset to a typical customer's value.
    """
    model = bundle["model"]
    if type(model).__name__ == "CatBoostClassifier":
        from catboost import Pool
        pool = Pool(X, cat_features=[c for c in bundle["cat_cols"] if c in X.columns])
        sv = model.get_feature_importance(pool, type="ShapValues")[0]
        contrib = pd.Series(sv[:-1], index=X.columns)
        method = "SHAP values (CatBoost)"
    elif hasattr(model, "steps") and bundle.get("linear_background") is not None:
        prep, clf = model[:-1], model.steps[-1][1]
        z = np.asarray(prep.transform(X)).ravel()
        parts = clf.coef_.ravel() * (z - bundle["linear_background"])
        names = prep.get_feature_names_out()
        owner = []
        for n in names:
            base = n.split("__", 1)[-1]
            match = [c for c in X.columns if base == c or base.startswith(c + "_")]
            owner.append(max(match, key=len) if match else base)
        contrib = pd.Series(parts, index=owner).groupby(level=0).sum().reindex(X.columns, fill_value=0.0)
        method = "coefficient × (value − average customer)"
    else:
        base = _logit(predict_proba(bundle, X))[0]
        rows = []
        for c in X.columns:
            Xc = X.copy()
            Xc[c] = bundle["typical_features"].get(c, Xc[c].iloc[0])
            rows.append(Xc)
        alt = _logit(predict_proba(bundle, pd.concat(rows, ignore_index=True)))
        contrib = pd.Series(base - alt, index=X.columns)
        method = "change vs. a typical value for that feature"
    return contrib.reindex(contrib.abs().sort_values(ascending=False).index), method
