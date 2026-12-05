# Export the tuned Logistic Regression for the web demo (Churn risk explorer page).
# Writes churn_model_web.json: coefficients, scaler means/scales, one-hot categories, tuned threshold,
# test metrics and the slider ranges (aggregates only, no customer rows). Needs build_schema() from the cell above.
import json
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

LR_NAME = "Logistic Regression"
lr = best_models[LR_NAME]
prep, clf = lr.named_steps["prep"], lr.named_steps["clf"]
scaler, onehot = prep.named_transformers_["num"], prep.named_transformers_["cat"]
num_cols, cat_cols = list(prep.transformers_[0][2]), list(prep.transformers_[1][2])
names = list(prep.get_feature_names_out())
coef = clf.coef_.ravel()
background = np.asarray(prep.transform(X_train).mean(axis=0)).ravel()   # average design row, for the "why" bars

design = []
for i, n in enumerate(names):
    kind, base = n.split("__", 1)
    if kind == "num":
        j = num_cols.index(base)
        design.append([base, "num", None, float(coef[i]), float(background[i]), float(scaler.mean_[j]), float(scaler.scale_[j])])
    else:
        owner = max([c for c in cat_cols if base.startswith(c + "_")], key=len)
        design.append([owner, "cat", base[len(owner) + 1:], float(coef[i]), float(background[i]), None, None])

# categories the encoder grouped as "infrequent" (fewer than min_frequency rows) and the ones it knows
infrequent = {c: [str(v) for v in (onehot.infrequent_categories_[j] if onehot.infrequent_categories_[j] is not None else [])]
              for j, c in enumerate(cat_cols)}
known = {c: [str(v) for v in onehot.categories_[j]] for j, c in enumerate(cat_cols)}

thr = thresholds[LR_NAME]
p_test = test_proba[LR_NAME]
pred = (p_test >= thr).astype(int)
web = {
    "model_name": LR_NAME, "trained_on": "real", "threshold": float(thr),
    "intercept": float(clf.intercept_[0]), "design": design, "infrequent": infrequent, "known": known,
    "feature_columns": list(X_train.columns), "params": {k: str(v) for k, v in clf.get_params().items() if k in ("C", "class_weight")},
    "metrics": {"ROC-AUC": float(roc_auc_score(y_test, p_test)), "PR-AUC": float(average_precision_score(y_test, p_test)),
                "Precision": float(precision_score(y_test, pred)), "Recall": float(recall_score(y_test, pred)),
                "F1": float(f1_score(y_test, pred)), "test rows": int(len(y_test))},
    "schema": build_schema(df),
}
web["snapshot_date"] = web["schema"]["dates"]["snapshot"]

# self-check: rebuild 200 test probabilities from the exported numbers alone, the way the web page does
Xs = X_test.head(200)
z = np.full(len(Xs), web["intercept"])
for own, kind, key, c, bg, mu, sc in design:
    v = (Xs[own].astype(float) - mu) / sc if kind == "num" else (
        Xs[own].astype(str).map(lambda s: "infrequent_sklearn" if (s in infrequent[own] or s not in known[own]) else s) == key).astype(float)
    z += c * np.asarray(v)
gap = np.abs(1 / (1 + np.exp(-z)) - lr.predict_proba(Xs)[:, 1]).max()
assert gap < 1e-6, f"export check failed: max gap {gap}"

with open("churn_model_web.json", "w", encoding="utf-8") as f:
    json.dump(web, f, ensure_ascii=False)
print(f"saved churn_model_web.json ({os.path.getsize('churn_model_web.json') / 1e3:.0f} KB): {LR_NAME}, "
      f"threshold {thr:.3f}, test ROC-AUC {web['metrics']['ROC-AUC']:.4f}, export check max gap {gap:.1e}")
try:
    from google.colab import files
    files.download("churn_model_web.json")
except ImportError:
    pass
