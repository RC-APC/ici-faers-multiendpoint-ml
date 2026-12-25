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
# Distinct hue + line style + marker within each panel (main-figure palette)
STYLE = {
 'drug_ineffective':      ('#C0392B', '-',  'o'),
 'disease_progression':   ('#E67E22', '--', 's'),
 'neoplasm_progression':  ('#8E44AD', '-.', '^'),
 'ir_colitis':            ('#2980B9', '-',  'o'),
 'ir_pneumonitis':        ('#E67E22', '--', 's'),
 'ir_hepatitis':          ('#27AE60', '-.', '^'),
 'ir_thyroiditis':        ('#8E44AD', ':',  'D'),
 'infection':             ('#27AE60', '-',  'o'),
 'hyperglycemia':         ('#E67E22', '--', 's'),
 'adrenal_insufficiency': ('#8E44AD', '-.', '^'),
 'death':                 ('#7F8C8D', ':',  'D'),
}
NAMES = {
 'drug_ineffective':'drug ineffective','disease_progression':'disease progression',
 'neoplasm_progression':'neoplasm progression','ir_colitis':'colitis-related',
 'ir_pneumonitis':'pneumonitis-related','ir_hepatitis':'hepatitis-related',
 'ir_thyroiditis':'thyroid dysfunction','infection':'infection',
 'hyperglycemia':'hyperglycaemia','adrenal_insufficiency':'adrenal insufficiency','death':'death',
}
FAMILIES = [
 ('A. Efficacy endpoints', ['drug_ineffective','disease_progression','neoplasm_progression']),
 ('B. Immune-related adverse events', ['ir_colitis','ir_pneumonitis','ir_hepatitis','ir_thyroiditis']),
 ('C. Toxicity and reference', ['infection','hyperglycemia','adrenal_insufficiency','death']),
]

plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
for ax, (title, keys) in zip(axes, FAMILIES):
    for ep in keys:
        rates = [eps[ep]['by_band'][b]['rate'] for b in BANDS]
        rates = [100*x if x is not None else 0 for x in rates]
        c, ls, mk = STYLE[ep]
        ax.plot(range(4), rates, marker=mk, linestyle=ls, linewidth=2, markersize=6,
                color=c, label=NAMES.get(ep, ep))
    ax.set_xticks(range(4))
    ax.set_xticklabels(XLAB, fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold', loc='left')
    ax.set_xlabel('Time from ICI start to report', fontsize=9.5)
    ax.grid(alpha=0.25, linestyle='--')
    ax.legend(fontsize=8.3, frameon=True, facecolor='white', edgecolor='none',
              framealpha=.95, loc='best', labelspacing=0.4, borderpad=0.35, handlelength=2.8)
axes[0].set_ylabel('Reports co-reporting endpoint (%)', fontsize=10)
fig.text(0.5, -0.02,
         'Time-to-report is a reporting-timing proxy, not time to adverse-event onset; '
         'openFDA provides no reaction onset date.',
         ha='center', fontsize=8, style='italic', color='#555555')
plt.tight_layout()
fig.savefig(OUT, dpi=220, bbox_inches='tight', facecolor='white')
print('WROTE', OUT, os.path.getsize(OUT))
