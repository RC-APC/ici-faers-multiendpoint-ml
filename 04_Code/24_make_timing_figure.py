# -*- coding: utf-8 -*-
"""Figure S3 report-timing curve."""
import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PKG = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = PKG + "/03_Statistics_JSON/timing_results.json"
OUT = PKG + "/06_Figures/Figure_S3_report_timing.png"
r = json.load(open(RES, encoding='utf-8'))
eps = r['endpoints']

BANDS = ['<=30d', '31-90d', '91-365d', '>365d']
XLAB = ['≤30 d', '31–90 d', '91–365 d', '>365 d']
COLORS = {
 'drug_ineffective':'#c0392b','disease_progression':'#e67e22','neoplasm_progression':'#d35400',
 'ir_colitis':'#2980b9','ir_pneumonitis':'#3498db','ir_hepatitis':'#1f618d','ir_thyroiditis':'#5dade2',
 'infection':'#27ae60','hyperglycemia':'#2ecc71','adrenal_insufficiency':'#1e8449','death':'#7f8c8d',
}
FAMILIES = [
 ('A. Efficacy endpoints', ['drug_ineffective','disease_progression','neoplasm_progression']),
 ('B. Immune-related adverse events', ['ir_colitis','ir_pneumonitis','ir_hepatitis','ir_thyroiditis']),
 ('C. Toxicity and reference', ['infection','hyperglycemia','adrenal_insufficiency','death']),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
for ax, (title, keys) in zip(axes, FAMILIES):
    for ep in keys:
        rates = [eps[ep]['by_band'][b]['rate'] for b in BANDS]
        rates = [100*x if x is not None else 0 for x in rates]
        ax.plot(range(4), rates, marker='o', linewidth=2, markersize=6,
                color=COLORS[ep], label={'drug_ineffective':'drug ineffective','disease_progression':'disease progression','neoplasm_progression':'neoplasm progression','ir_colitis':'colitis-related','ir_pneumonitis':'pneumonitis-related','ir_hepatitis':'hepatitis-related','ir_thyroiditis':'thyroid dysfunction','infection':'infection','hyperglycemia':'hyperglycaemia','adrenal_insufficiency':'adrenal insufficiency','death':'death'}.get(ep,ep))
    ax.set_xticks(range(4))
    ax.set_xticklabels(XLAB, fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Time from ICI start to report', fontsize=9)
    ax.grid(alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=7.2, frameon=True, facecolor='white', edgecolor='none', framealpha=0.9, loc='best', labelspacing=0.35, borderpad=0.3)
axes[0].set_ylabel('Reports co-reporting endpoint (%)', fontsize=10)
fig.suptitle(f"Outcome co-reporting by report timing (n={r['audit']['valid_ttr_-30_to_3650']:,} with ICI start date)",
             fontsize=12, fontweight='bold', y=1.01)
fig.text(0.5, -0.02,
         'Time-to-report is a reporting-timing proxy, not time to adverse-event onset; '
         'openFDA provides no reaction onset date.',
         ha='center', fontsize=8, style='italic', color='#555555')
plt.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches='tight', facecolor='white')
print('WROTE', OUT, os.path.getsize(OUT))
