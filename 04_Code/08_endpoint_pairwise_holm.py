"""Paired bootstrap of all 55 pairwise endpoint ROC-AUC differences with Holm-Bonferroni multiplicity control."""
import os
import json
import itertools
import numpy as np
from scipy.stats import rankdata

PKG = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(PKG, "04_Code", "exact_endpoint_artifacts.npz")
OUT = os.path.join(PKG, "03_Statistics_JSON", "endpoint_pairwise_holm.json")
B = 2000
SEED = 42


def auc_from_scores(y, p):
    """Mann-Whitney U / average-rank AUC with tie handling (equals sklearn roc_auc_score)."""
    n = y.size
    n1 = int(y.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p, method="average")
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def main():
    z = np.load(ART, allow_pickle=True)
    eps = [str(e) for e in z["endpoints"]]
    Y = z["Y"][:, z["test_idx"]].astype(np.int8)          # (11, n_test)
    P = np.asarray(z["pred_test"], dtype=np.float64)      # (11, n_test)
    n = Y.shape[1]
    k = len(eps)
    obs = np.array([auc_from_scores(Y[i], P[i]) for i in range(k)])
    rng = np.random.default_rng(SEED)
    boot = np.empty((B, k), dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        for i in range(k):
            boot[b, i] = auc_from_scores(Y[i, idx], P[i, idx])

    pairs = []
    for i, j in itertools.combinations(range(k), 2):
        d_obs = obs[i] - obs[j]
        d_boot = boot[:, i] - boot[:, j]
        centre = d_boot.mean()
        # two-sided paired-bootstrap test centred under H0: Delta = 0
        p_raw = (1.0 + int(np.sum(np.abs(d_boot - centre) >= abs(d_obs)))) / (B + 1.0)
        lo, hi = np.percentile(d_boot, [2.5, 97.5])
        pairs.append({
            "endpoint_i": eps[i], "endpoint_j": eps[j],
            "auc_i": round(float(obs[i]), 4), "auc_j": round(float(obs[j]), 4),
            "delta_obs": round(float(d_obs), 4),
            "boot_mean": round(float(centre), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided_raw": round(float(p_raw), 6),
            "_i": i, "_j": j,
        })

    # Holm-Bonferroni across all 55 pairwise comparisons
    m = len(pairs)
    order = sorted(range(m), key=lambda t: pairs[t]["p_two_sided_raw"])
    running = 0.0
    for rank, t in enumerate(order):
        adj = min(1.0, max(running, (m - rank) * pairs[t]["p_two_sided_raw"]))
        running = adj
        pairs[t]["p_holm_all55"] = round(float(adj), 6)
        pairs[t]["holm_rank"] = rank + 1

    # Secondary family: 10 comparisons of each endpoint against the primary endpoint
    primary = "drug_ineffective"
    sub = [t for t, q in enumerate(pairs)
           if q["endpoint_i"] == primary or q["endpoint_j"] == primary]
    sub_order = sorted(sub, key=lambda t: pairs[t]["p_two_sided_raw"])
    running = 0.0
    for rank, t in enumerate(sub_order):
        adj = min(1.0, max(running, (len(sub) - rank) * pairs[t]["p_two_sided_raw"]))
        running = adj
        pairs[t]["p_holm_vs_primary10"] = round(float(adj), 6)

    for q in pairs:
        q.pop("_i"); q.pop("_j")

    n_sig55 = sum(1 for q in pairs if q["p_holm_all55"] < 0.05)
    n_sig10 = sum(1 for t in sub if pairs[t]["p_holm_vs_primary10"] < 0.05)
    out = {
        "analysis": "paired bootstrap endpoint-to-endpoint ROC-AUC comparisons with Holm-Bonferroni control",
        "matching": "exact MedDRA Preferred Term strings returned in openFDA reactionmeddrapt, no substring matching",
        "test_n": int(n),
        "B": B, "seed": SEED,
        "resampling": "paired nonparametric bootstrap of test reports (common index draw across all 11 endpoints, preserving joint label/score dependence)",
        "p_value": "two-sided, centred on the bootstrap mean of Delta AUC under H0: Delta = 0; (1 + #{|Delta* - mean| >= |Delta_obs|}) / (B + 1)",
        "families": {
            "all_55_pairwise": {"m": m, "n_significant_holm_0.05": n_sig55},
            "vs_primary_10": {"m": len(sub), "n_significant_holm_0.05": n_sig10},
        },
        "endpoint_auc": {eps[i]: round(float(obs[i]), 4) for i in range(k)},
        "pairs": pairs,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("wrote", OUT, "| pairs:", m, "| Holm55 sig:", n_sig55, "| Holm10 sig:", n_sig10)
    sig = [q for q in pairs if q["p_holm_all55"] < 0.05]
    for q in sorted(sig, key=lambda x: x["p_holm_all55"]):
        print("  SIG", q["endpoint_i"], "vs", q["endpoint_j"], "d=", q["delta_obs"],
              "p_raw=", q["p_two_sided_raw"], "p_holm=", q["p_holm_all55"])


if __name__ == "__main__":
    main()
