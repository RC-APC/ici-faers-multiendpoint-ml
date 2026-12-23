"""Model-family and age-imputation robustness comparisons."""
import json, os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb

BASE = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(BASE, "04_Code", "frozen_artifacts.npz")
OUT = os.path.join(BASE, "03_Statistics_JSON", "model_family_robustness.json")
SEED, B = 42, 2000

d = np.load(ART, allow_pickle=True)
X, y, tr, te, F = d["X"], d["y"], d["train_idx"], d["test_idx"], [str(z) for z in d["FEATS"]]
p_frozen = d["p_raw"] if len(d["p_raw"]) == len(te) else d["p_raw"][te]
assert len(p_frozen) == len(te)
ia, im = F.index("age_years"), F.index("age_missing")
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
print("frozen HGB AUC", round(float(roc_auc_score(yte, p_frozen)), 4), flush=True)
pos_tr, neg_tr = np.where(ytr == 1)[0], np.where(ytr == 0)[0]

# bootstrap index generator (stratified by class, fixed seed)
rng = np.random.default_rng(SEED)
idx_pos = np.sort(np.where(yte == 1)[0])
idx_neg = np.sort(np.where(yte == 0)[0])
boots = []
for _ in range(B):
    bp = rng.choice(idx_pos, size=len(idx_pos), replace=True)
    bn = rng.choice(idx_neg, size=len(idx_neg), replace=True)
    boots.append(np.concatenate([bp, bn]))

def ci_and_delta(p, pref):
    a = roc_auc_score(yte, p)
    bs = np.array([roc_auc_score(yte[idx], p[idx]) for idx in boots])
    bd = np.array([roc_auc_score(yte[idx], p[idx]) - roc_auc_score(yte[idx], pref[idx]) for idx in boots])
    return {
        "auc": round(float(a), 4),
        "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
        "delta_vs_hgb": round(float(a - roc_auc_score(yte, pref)), 4),
        "delta_ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    }

models = {
    "HGB frozen (reference)": None,
    "LightGBM": lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=20, class_weight="balanced", random_state=SEED,
                                  n_jobs=-1, verbose=-1),
    "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9,
                                 scale_pos_weight=float((ytr == 0).sum() / (ytr == 1).sum()),
                                 eval_metric="auc", random_state=SEED, n_jobs=-1, tree_method="hist"),
    "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    "HGB default schedule, max_leaf_nodes=15": HistGradientBoostingClassifier(max_leaf_nodes=15, class_weight="balanced", random_state=SEED),
    "HGB default schedule, max_leaf_nodes=31": HistGradientBoostingClassifier(max_leaf_nodes=31, class_weight="balanced", random_state=SEED),
}

res = {"seed": SEED, "bootstrap": B, "test_n": int(len(yte)), "test_pos": int(yte.sum()),
       "features": len(F), "primary_endpoint": "drug_ineffective",
       "schedule_note": "Frozen HGB: max_iter=150, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0. The two HGB capacity variants use scikit-learn defaults (max_iter=100, learning_rate=0.1, l2_regularization=0) with max_leaf_nodes changed only; they are not controlled one-parameter perturbations of the frozen model.",
       "model_family": {}, "age_imputation": {}}
preds = {}
for name, mdl in models.items():
    t0 = time.time()
    if mdl is None:
        p = p_frozen
    else:
        mdl.fit(Xtr, ytr)
        p = mdl.predict_proba(Xte)[:, 1]
    preds[name] = p
    stat = ci_and_delta(p, p_frozen)
    if name.startswith("HGB default schedule"):
        stat["note"] = "scikit-learn defaults (max_iter=100, learning_rate=0.1, l2_regularization=0); not identical to frozen schedule"
    stat["fit_seconds"] = round(time.time() - t0, 2)
    res["model_family"][name] = stat
    print(name, stat, flush=True)

# Age-imputation sensitivity: development-set observed-age median (65) instead of full-cohort median (64)
train_obs_median = float(np.median(Xtr[ia][Xtr[im] == 0]))
cohort_obs_median = float(np.median(X[:, ia][X[:, im] == 0]))
X_alt = X.copy()
X_alt[X_alt[:, im] == 1, ia] = train_obs_median
alt = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
alt.fit(X_alt[tr], ytr)
p_alt = alt.predict_proba(X_alt[te])[:, 1]
res["age_imputation"] = {
    "frozen_imputation_constant": 64,
    "full_cohort_observed_age_median": cohort_obs_median,
    "development_observed_age_median": train_obs_median,
    "missing_age_count": int(X[:, im].sum()),
    "sensitivity": ci_and_delta(p_alt, p_frozen),
}
print("AGE", res["age_imputation"], flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print("SAVED", OUT)
