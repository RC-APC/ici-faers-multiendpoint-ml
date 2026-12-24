# -*- coding: utf-8 -*-
"""Main Figures 2-4 from exact-PT endpoint results."""
import os, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = BASE + "/06_Figures"
E = json.load(open(BASE + "/03_Statistics_JSON/exact_endpoint_results.json", encoding="utf-8"))["endpoints"]
H1 = json.load(open(BASE + "/03_Statistics_JSON/bootstrap_corrected.json", encoding="utf-8"))["h1"]
prim = E["drug_ineffective"]

FAM_COLOR = {'efficacy': '#C0392B', 'irae': '#2980B9', 'toxicity': '#E67E22', 'reference': '#7F8C8D'}
FAM_LABEL = {'efficacy': 'Efficacy failure', 'irae': 'Immune-related AE term set',
             'toxicity': 'Toxicity', 'reference': 'Death (reference)'}
DISPLAY = {
    'ir_thyroiditis': 'thyroid dysfunction-related terms',
    'ir_colitis': 'colitis-related terms', 'ir_pneumonitis': 'pneumonitis-related terms',
    'ir_hepatitis': 'hepatitis-related terms', 'drug_ineffective': 'drug ineffective',
    'disease_progression': 'disease progression', 'neoplasm_progression': 'neoplasm progression',
    'infection': 'infection', 'hyperglycemia': 'hyperglycaemia',
    'adrenal_insufficiency': 'adrenal insufficiency', 'death': 'death (reference)'}
def dlabel(ep): return DISPLAY.get(ep, ep.replace('_', ' '))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})

# Figure 2
order = sorted(E.items(), key=lambda x: -x[1]["roc_auc"]["point"])
fig, ax = plt.subplots(figsize=(9, 6.5))
for i, (ep, d) in enumerate(order):
    a = d["roc_auc"]; y = len(order) - 1 - i
    ax.plot([a["lo"], a["hi"]], [y, y], color=FAM_COLOR[d["family"]], lw=1.8, zorder=2)
    ax.plot([a["point"]], [y], "o", color=FAM_COLOR[d["family"]], ms=7, zorder=3)
    ax.text(-0.012, y, dlabel(ep), ha="right", va="center", fontsize=9)
    ax.text(a["hi"] + 0.008, y, f"{a['point']:.3f} ({a['lo']:.3f}-{a['hi']:.3f})", va="center", fontsize=8.5, color="#2C3E50")
ax.axvline(0.5, color="#BDC3C7", ls="--", lw=1)
ax.set_xlim(0.42, 0.99); ax.set_ylim(-0.7, len(order) - 0.2)
ax.set_xlabel('ROC-AUC on temporal holdout (2023–Sep 2026), bootstrap 95% CI')
ax.set_yticks([]); ax.grid(axis="x", alpha=.15)
fig.legend(handles=[Patch(color=FAM_COLOR[k], label=FAM_LABEL[k]) for k in ['efficacy', 'irae', 'toxicity', 'reference']],
           loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=4, fontsize=8.5, frameon=False)
fig.text(0.02, 0.985, 'Temporal-test discrimination across 11 report-level endpoints', fontsize=12, weight="bold", ha="left", va="top")
fig.tight_layout(rect=(0, 0.055, 1, 0.955))
fig.savefig(OUT + '/Figure_2_endpoint_roc_auc.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)

# Figure 3
fig, ax = plt.subplots(figsize=(7.5, 4.7))
imp = prim["shap_meanabs"]
names = list(imp.keys())[::-1]; vals = [imp[n] for n in names]
cols = []
for n in names:
    if n.startswith("ici_"): cols.append("#C0392B")
    elif n.startswith("gc_"): cols.append("#E67E22")
    else: cols.append("#95A5A6")
ax.barh(range(len(names)), vals, color=cols)
NICE = {'n_ae': 'number of AE terms', 'year': 'calendar year', 'n_drugs': 'number of drugs',
        'age_years': 'patient age', 'age_missing': 'age missing indicator'}
ax.set_yticks(range(len(names)))
ax.set_yticklabels([NICE.get(n, n.replace('gc_', 'GC: ').replace('ici_', 'ICI: ').replace('_', ' ')) for n in names], fontsize=9)
ax.set_xlabel('mean |SHAP value|')
ax.set_title('Feature importance — primary endpoint (drug ineffectiveness)', fontsize=11, weight="bold", loc="left")
ax.grid(axis="x", alpha=.15)
fig.tight_layout()
fig.savefig(OUT + '/Figure_3_SHAP_importance.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)

# Figure 4
fig, ax = plt.subplots(figsize=(7.5, 4.5))
xs, ys, los, his, labs = [], [], [], [], []
GLAB = {'A': 'A: no GC co-report', 'B': 'B: GC co-report,\nno chronic-immune indicators', 'C': 'C: GC co-report\nwith chronic-immune indicators'}
for g in "ABC":
    s = prim["stratified"][g]
    xs.append(GLAB[g]); ys.append(s["point"]); los.append(s["point"] - s["lo"]); his.append(s["hi"] - s["point"])
    labs.append(f"{s['point']:.3f} ({s['lo']:.3f}–{s['hi']:.3f})\nn = {s['n_pos']} positives")
cols = ['#95A5A6', '#E67E22', '#C0392B']
ax.bar(range(len(xs)), ys, color=cols, width=.55, zorder=2)
ax.errorbar(range(len(xs)), ys, yerr=[los, his], fmt="none", ecolor="#2C3E50", capsize=5, lw=1.4, zorder=3)
for i, l in enumerate(labs):
    ax.text(i, ys[i] + his[i] + 0.012, l, ha="center", va="bottom", fontsize=9)
ax.axhline(0.5, color="#BDC3C7", ls="--", lw=1)
ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, fontsize=9)
ax.set_ylim(0.5, max(ys[i] + his[i] for i in range(len(ys))) + 0.09)
ax.set_ylabel('ROC-AUC (bootstrap 95% CI)')
ax.grid(axis="y", alpha=.15)
ax.set_title('Primary endpoint by GC-reporting stratum', fontsize=11.5, weight="bold", loc="left")
ax.text(0.015, 0.97, f"B − A difference {H1['delta']:.3f} (95% CI {H1['lo']:.3f}–{H1['hi']:.3f})",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=.3", fc="#FDFEFE", ec="#BDC3C7"))
fig.tight_layout()
fig.savefig(OUT + '/Figure_4_stratified_auc.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)
# Figure 5: reporting-complexity ablation (primary endpoint)
RF = json.load(open(BASE + "/03_Statistics_JSON/reporting_free_model_results.json", encoding="utf-8"))["variants"]
order5 = ["M0_full_28", "M1_drop_n_ae_27", "M1b_drop_n_drugs_only_27",
          "M1c_drop_year_only_27", "M2_drop_n_ae_n_drugs_26", "M3_patient_prescription_only_25"]
short5 = {"M0_full_28": "M0  Full (28 features)",
          "M1_drop_n_ae_27": "M1  Drop n_ae",
          "M1b_drop_n_drugs_only_27": "M1b  Drop n_drugs",
          "M1c_drop_year_only_27": "M1c  Drop year",
          "M2_drop_n_ae_n_drugs_26": "M2  Drop n_ae + n_drugs",
          "M3_patient_prescription_only_25": "M3  Drop n_ae + n_drugs + year"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
for i, k in enumerate(order5):
    d = RF[k]; a = d["roc_auc"]; y = len(order5) - 1 - i
    c = "#C0392B" if k.startswith("M2") or k.startswith("M3") else ("#E67E22" if k.startswith("M1b") else "#2C3E50")
    ax1.plot([a["lo"], a["hi"]], [y, y], color=c, lw=1.8, zorder=2)
    ax1.plot(a["point"], y, "o", color=c, ms=7, zorder=3)
    delta = d["delta_vs_M0"]["delta"]
    dtxt = "reference" if i == 0 else f"{delta:+.3f}"
    ax1.text(0.785, y, f"{a['point']:.3f} ({a['lo']:.3f}–{a['hi']:.3f})  Δ {dtxt}",
             ha="right", va="center", fontsize=8.3, color="#2C3E50")
ax1.set_yticks(range(len(order5)))
ax1.set_yticklabels([short5[k] for k in order5][::-1], fontsize=9)
ax1.axvline(0.7203, color="#BDC3C7", ls="--", lw=1)
ax1.set_xlim(0.60, 0.80); ax1.set_ylim(-0.6, len(order5) - 0.4)
ax1.set_xlabel("Temporal-test ROC-AUC (bootstrap 95% CI)")
ax1.set_title("A  Overall discrimination by feature-removal variant", fontsize=10.5, weight="bold", loc="left")
ax1.grid(axis="x", alpha=.15)

xs5 = [k.split("_")[0] for k in order5]
for g, col, name in [("A", "#95A5A6", "A: no GC co-report"),
                     ("B", "#E67E22", "B: GC co-report, no chronic-immune indicators"),
                     ("C", "#C0392B", "C: GC co-report with chronic-immune indicators")]:
    pts5 = [RF[k]["strata_auc"][g]["point"] for k in order5]
    ax2.plot(range(len(order5)), pts5, "-o", color=col, lw=1.7, ms=6, label=name, zorder=3)
ax2.set_xticks(range(len(order5))); ax2.set_xticklabels(xs5, fontsize=9)
ax2.axhline(0.5, color="#BDC3C7", ls="--", lw=1)
ax2.set_ylim(0.50, 0.82); ax2.set_ylabel("Stratum-specific ROC-AUC")
ax2.set_xlabel("Feature-removal variant (M0–M3 as in panel A)")
ax2.set_title("B  GC-reporting strata and H1 (B − A)", fontsize=10.5, weight="bold", loc="left")
ax2.grid(axis="y", alpha=.15)
h0 = RF["M0_full_28"]["H1_B_minus_A"]; h2 = RF["M2_drop_n_ae_n_drugs_26"]["H1_B_minus_A"]
ax2.text(0.02, 0.97, f"H1 (B − A): M0 {h0['delta']:.3f} → M2 {h2['delta']:.3f}",
         transform=ax2.transAxes, ha="left", va="top", fontsize=8.6,
         bbox=dict(boxstyle="round,pad=.3", fc="#FDFEFE", ec="#BDC3C7"))
ax2.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=.95)
fig.suptitle("Reporting-complexity ablation — primary endpoint (drug ineffectiveness)",
             fontsize=12.5, weight="bold", ha="left", x=0.015, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.955))
fig.savefig(OUT + "/Figure_5_reporting_complexity_ablation.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Figures 2-5 regenerated")
