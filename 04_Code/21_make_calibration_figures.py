# -*- coding: utf-8 -*-
"""Calibration figure with equal-count bins and bootstrap error bars."""
import os
# --- R8 path configuration (override via env vars) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ml_poc')))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PKG = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAN_PATH = os.path.join(PKG, '03_Statistics_JSON', 'audit_calibration_canonical.json')
if os.path.exists(CAN_PATH):
    CAN = json.load(open(CAN_PATH, encoding='utf-8'))
    FIG = os.path.join(PKG, '06_Figures', 'Figure_S1_calibration.png')
else:
    BASE = os.path.abspath(os.path.join(BASE_DIR, '..'))
    CAN = json.load(open(BASE + '/ml_poc/audit_calibration_canonical.json', encoding='utf-8'))
    FIG = BASE + '/figures/FigS1_calibration.png'
EXT = CAN  # canonical file already carries CIs under curve_*_deciles

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
BLUE = '#2980B9'   # main-figure palette (Figure 2/4/5)

# map extended CIs by bin for both curves
ci_raw = {b['bin']: (b['obs_lo'], b['obs_hi']) for b in EXT['curve_raw_deciles']}
ci_platt = {b['bin']: (b['obs_lo'], b['obs_hi']) for b in EXT['curve_platt_deciles']}

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.2, 4.8))

# ---------- Panel A: full range ----------
axA.plot([0, 1], [0, 1], 'k--', lw=1.1, label='Perfect calibration')
prev = CAN['test_prevalence']
axA.axhline(prev, color='grey', lw=0.8, ls=':', label=f'Test prevalence ({prev:.3f})')
cr = CAN['curve_raw_deciles']
axA.plot([b['mean_pred'] for b in cr], [b['obs_rate'] for b in cr], 'o-',
         color='#C0392B', lw=1.5, ms=5,
         label=f"Raw (class-weighted), Brier {CAN['brier_raw']['point']:.3f}")
cp = CAN['curve_platt_deciles']
axA.plot([b['mean_pred'] for b in cp], [b['obs_rate'] for b in cp], 's-',
         color=BLUE, lw=1.8, ms=5,
         label=f"Platt-calibrated, Brier {CAN['brier_platt']['point']:.3f}")
axA.set_xlabel('Mean predicted probability (decile)')
axA.set_ylabel('Observed proportion positive')
axA.set_title('A  Full-range calibration', fontsize=11, weight='bold', loc='left')
axA.legend(loc='upper left', fontsize=8.3, frameon=True, facecolor='white', edgecolor='none', framealpha=.95)
axA.set_xlim(-0.02, 1.02); axA.set_ylim(-0.02, max(0.35, max(b['obs_rate'] for b in cr) * 1.15))
axA.grid(alpha=0.25)
txt = (f"Raw slope {CAN['cal_raw']['slope']:.2f} / int {CAN['cal_raw']['intercept']:.2f}\n"
       f"Platt test slope {CAN['cal_platt']['slope']:.2f} / int {CAN['cal_platt']['intercept']:.2f}\n"
       f"BSS vs prevalence reference {CAN['brier_skill_platt']:.3f}")
axA.text(0.98, 0.03, txt, transform=axA.transAxes, fontsize=6.8, ha='right', va='bottom',
         bbox=dict(boxstyle='round', fc='white', ec='#bbb', alpha=0.9))

# ---------- Panel B: zoomed Platt with error bars + n ----------
axB.plot([0, 0.18], [0, 0.18], 'k--', lw=1.1, label='Perfect calibration')
axB.axhline(prev, color='grey', lw=0.8, ls=':', label=f'Test prevalence ({prev:.3f})')
xp = [b['mean_pred'] for b in cp]; yp = [b['obs_rate'] for b in cp]
yerr = [[yp[i] - ci_platt[cp[i]['bin']][0] for i in range(len(cp))],
        [ci_platt[cp[i]['bin']][1] - yp[i] for i in range(len(cp))]]
axB.errorbar(xp, yp, yerr=yerr, fmt='s-', color=BLUE, lw=1.8, ms=5,
             capsize=2.5, elinewidth=1.0, label='Platt-calibrated (95% CI)')
for b in cp:
    axB.annotate(f"n={b['n']:,}", (b['mean_pred'], b['obs_rate']),
                 textcoords='offset points', xytext=(0, 7), ha='center', fontsize=5.6, color='#444')
axB.set_xlabel('Mean predicted probability (decile, zoomed)')
axB.set_ylabel('Observed proportion positive')
axB.set_title('B  Platt calibration, temporal test set', fontsize=11, weight='bold', loc='left')
axB.legend(loc='upper left', fontsize=8.3, frameon=True, facecolor='white', edgecolor='none', framealpha=.95)
axB.set_xlim(-0.005, 0.185); axB.set_ylim(-0.005, 0.19)
axB.grid(alpha=0.25)
axB.text(0.98, 0.03,
         'Low deciles: observed > predicted (under-estimation);\nidentical ordering before/after Platt (AUC unchanged).',
         transform=axB.transAxes, fontsize=6.6, ha='right', va='bottom',
         bbox=dict(boxstyle='round', fc='white', ec='#bbb', alpha=0.9))

fig.tight_layout()
fig.savefig(FIG, dpi=220, bbox_inches='tight', facecolor='white')
print('saved', FIG)
