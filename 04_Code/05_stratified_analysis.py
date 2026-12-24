# -*- coding: utf-8 -*-
"""Within-stratum ROC-AUC and high-versus-low risk outcome-rate contrasts."""
import os, json, numpy as np
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = np.load(BASE + "/04_Code/exact_endpoint_artifacts.npz", allow_pickle=True)
fz = np.load(BASE + "/04_Code/frozen_artifacts.npz", allow_pickle=True)
ex = json.load(open(BASE + "/03_Statistics_JSON/exact_endpoint_results.json", encoding="utf8"))
ends = [str(x) for x in d["endpoints"]]
Y = d["Y"]; P = d["pred_test"]; te = d["test_idx"]
X = fz["X"]; FEATS = [str(x) for x in fz["FEATS"]]
grp = np.where(X[te][:, FEATS.index("group_C")] == 1, "C", np.where(X[te][:, FEATS.index("group_B")] == 1, "B", "A"))

def risk_contrast(y, p, scheme):
    y = np.asarray(y, int); p = np.asarray(p, float)
    if scheme == "tertile":
        hi = p >= np.quantile(p, 2.0/3.0); lo = p <= np.quantile(p, 1.0/3.0)
    else:
        med = np.median(p); hi = p >= med; lo = p < med
    a, n1 = int(y[hi].sum()), int(hi.sum()); c, n0 = int(y[lo].sum()), int(lo.sum())
    r1, r0 = (a/n1 if n1 else 0.0), (c/n0 if n0 else 0.0)
    out = {"scheme": scheme, "high_n": n1, "high_pos": a, "high_rate": round(r1, 4),
           "low_n": n0, "low_pos": c, "low_rate": round(r0, 4), "abs_diff": round(r1 - r0, 4)}
    if a > 0 and c > 0 and n1 > 0 and n0 > 0:
        rr = r1 / r0
        se = np.sqrt(1.0/a - 1.0/n1 + 1.0/c - 1.0/n0)
        out.update({"rr": round(float(rr), 3),
                    "rr_lo": round(float(np.exp(np.log(rr) - 1.96*se)), 3),
                    "rr_hi": round(float(np.exp(np.log(rr) + 1.96*se)), 3)})
    else:
        out.update({"rr": None, "rr_lo": None, "rr_hi": None, "note": "zero cell; outcome prevalence ratio not estimable"})
    return out

res = {"analysis": "stratified risk analysis (exact MedDRA PT endpoints; supplementary)",
       "data_sha256": "e4f6c2a115442fc3c76bcacd20351855e3799e0fea06e4fddaa59bccfcb3ed38",
       "n_dedup": 93494, "n_features": 28,
       "split": {"train_n": 46500, "test_n": 46994, "train_years": "2019-2022", "test_years": "2023-2026"},
       "risk_contrast_definition": {
           "overall": "top tertile vs bottom tertile of model-predicted probability in the temporal test set",
           "stratum_C": "top half vs bottom half (median split) of model-predicted probability within stratum C",
           "strata_AB": "top half vs bottom half (median split) of model-predicted probability within stratum A or B",
           "interpretation": "observed endpoint prevalence in each predicted-score group; exploratory score-group evidence, NOT patient-level calibrated risk"},
       "endpoints": {}}
for i, ep in enumerate(ends):
    y = Y[i][te]; p = P[i]; e = ex["endpoints"][ep]
    entry = {"family": e["family"], "n_positive_full": e["n_positive"], "test_pos_full": e["test_pos"],
             "stratified_auc": {}, "risk_contrast": {}}
    for g in "ABC":
        m = grp == g; npos = int(y[m].sum())
        entry["stratified_auc"][g] = {"n": int(m.sum()), "n_pos": npos,
            "auc": round(float(roc_auc_score(y[m], p[m])), 4) if npos >= 10 else None,
            "status": "estimable" if npos >= 10 else "insufficient positives (<10) for stable AUC"}
    entry["risk_contrast"]["overall_tertile"] = risk_contrast(y, p, "tertile")
    for g in "ABC":
        m = grp == g
        entry["risk_contrast"][f"stratum_{g}_median"] = risk_contrast(y[m], p[m], "median")
    res["endpoints"][ep] = entry
    print(ep, "C AUC", entry["stratified_auc"]["C"]["auc"], "C OPR", entry["risk_contrast"]["stratum_C_median"]["rr"], flush=True)
with open(BASE + "/03_Statistics_JSON/stratified_risk_results.json", "w", encoding="utf8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("SAVED")
