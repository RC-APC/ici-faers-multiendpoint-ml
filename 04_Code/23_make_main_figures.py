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
print("Figures 2-4 regenerated")
