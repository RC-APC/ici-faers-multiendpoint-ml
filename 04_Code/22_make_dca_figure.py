# -*- coding: utf-8 -*-
"""Decision-curve analysis figure."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PKG = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get('FAERS_FIGURES_DIR', os.path.join(PKG, '06_Figures'))
os.makedirs(OUT, exist_ok=True)
D = np.load(os.path.join(os.environ.get('FAERS_DCA_OUT', os.path.join(PKG, '03_Statistics_JSON')), 'dca_curves.npz'))
ths = D['thresholds']; nb = D['nb_model']; na = D['nb_all']; lo = D['lo']; hi = D['hi']

plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False})
fig, ax = plt.subplots(figsize=(7.2,5.2), dpi=220)
ax.plot(ths, nb, 'o-', color='#2980B9', lw=2, ms=3.5, label='Calibrated model')
ax.fill_between(ths, lo, hi, color='#2980B9', alpha=0.15, lw=0, label='95% CI (bootstrap)')
ax.plot(ths, na, 's--', color='#C0392B', lw=1.6, ms=3, label='Treat all')
ax.axhline(0, color='#7F8C8D', lw=1.2, ls=':', label='Treat none')
ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
ax.set_xlim(0.01,0.50); ax.set_ylim(-0.06,0.10)
ax.legend(fontsize=8.5, loc='upper right', frameon=True, facecolor='white', edgecolor='none', framealpha=.95)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT,'Figure_S2_decision_curve.png'), bbox_inches='tight')
plt.close(fig)
print('saved Figure_S2_decision_curve.png')

# ---------- graphical abstract ----------
fig, ax = plt.subplots(figsize=(11,6.4), dpi=200)
ax.set_xlim(0,110); ax.set_ylim(0,64); ax.axis('off')

def box(x,y,w,h,lines,fc='#ffffff',ec='#333',fs=10.2):
    b=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',
                     linewidth=1.1,edgecolor=ec,facecolor=fc)
    ax.add_patch(b)
    n=len(lines); lh=h/(n+1)
    for i,ln in enumerate(lines):
        ax.text(x+w/2, y+h-lh*(i+1), ln, ha='center', va='center',
                fontsize=(fs+1.4 if i==0 else fs),
                fontweight=('bold' if i==0 else 'normal'), color='#222')

def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,
                                 lw=1.4,color='#444'))

box(2,23,18,18,['FAERS 2019–2026','98,012 reports','→ 93,494 dedup'])
arrow(20,32,25,32)
box(25,23,18,18,['28 features','age, sex, drugs','GC + ICI, strata'])
arrow(43,32,48,32)
box(48,23,18,18,['11 endpoints','efficacy / irAE','/ toxicity / death'])
arrow(66,32,71,32)
box(71,23,18,18,['Temporal split','train 2019–22','test 2023–26'])
arrow(89,32,94,32)
box(94,23,14,18,['HGB + LR','SHAP','bootstrap'])

# bottom results row
box(2,3,25,13,['Primary AUC 0.720','(0.710–0.731)','PR-AUC 0.162'],fc='#eaf2fb')
box(31,3,25,13,['GC strata B>A','ΔAUC 0.093','(0.068–0.117)'],fc='#eaf2fb')
box(60,3,25,13,['Platt Brier','0.239 → 0.042','slope 0.724'],fc='#eaf2fb')
box(89,3,19,13,['Score groups','C: OPR 2–4','exploratory'],fc='#eaf2fb')

ax.text(55,60,'Multi-dimensional outcome classification during ICI therapy',
        ha='center',va='center',fontsize=15,fontweight='bold',color='#1a1a1a')
ax.text(55,54.5,'A single frozen feature set classifies eleven outcomes; glucocorticoid-reporting strata show distinct patterns',
        ha='center',va='center',fontsize=10.5,color='#444')
ax.text(55,46,'Report-level co-reporting probabilities from spontaneous reports — not calibrated patient risk',
        ha='center',va='center',fontsize=10,color='#8a3b3b')
for x in [14,34,57,76,101]:
    arrow(x,23,x,17)
fig.tight_layout()
fig.savefig(os.path.join(OUT,'Graphical_Abstract.png'), bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved Graphical_Abstract.png')
