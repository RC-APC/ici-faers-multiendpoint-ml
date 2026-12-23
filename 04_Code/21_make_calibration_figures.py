# -*- coding: utf-8 -*-
"""Calibration figure with equal-count bins and bootstrap error bars."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CAN = json.load(open(os.path.join(BASE_DIR, '03_Statistics_JSON', 'audit_calibration_canonical.json'), encoding='utf-8'))
EXT = CAN  # canonical file already carries CIs under curve_*_deciles
FIG = os.path.join(BASE_DIR, '06_Figures', 'FigS1_calibration.png')
os.makedirs(os.path.dirname(FIG), exist_ok=True)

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
         color='#1F4E79', lw=1.8, ms=5,
         label=f"Platt-calibrated, Brier {CAN['brier_platt']['point']:.3f}")
axA.set_xlabel('Mean predicted probability (decile)')
axA.set_ylabel('Observed proportion positive')
axA.set_title('A  Full-range calibration')
axA.legend(loc='upper left', fontsize=7.2)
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
axB.errorbar(xp, yp, yerr=yerr, fmt='s-', color='#1F4E79', lw=1.8, ms=5,
             capsize=2.5, elinewidth=1.0, label='Platt-calibrated (95% CI)')
for b in cp:
    axB.annotate(f"n={b['n']:,}", (b['mean_pred'], b['obs_rate']),
                 textcoords='offset points', xytext=(0, 7), ha='center', fontsize=5.6, color='#444')
axB.set_xlabel('Mean predicted probability (decile, zoomed)')
axB.set_ylabel('Observed proportion positive')
axB.set_title('B  Platt calibration, temporal test set')
axB.legend(loc='upper left', fontsize=7.2)
axB.set_xlim(-0.005, 0.185); axB.set_ylim(-0.005, 0.19)
axB.grid(alpha=0.25)
axB.text(0.98, 0.03,
         'Low deciles: observed > predicted (under-estimation);\nidentical ordering before/after Platt (AUC unchanged).',
         transform=axB.transAxes, fontsize=6.6, ha='right', va='bottom',
         bbox=dict(boxstyle='round', fc='white', ec='#bbb', alpha=0.9))

fig.suptitle('Figure S1. Calibration of the drug-ineffective classifier (temporal test set, frozen model)',
             fontsize=10.5, y=1.01)
fig.tight_layout()
fig.savefig(FIG, dpi=170, bbox_inches='tight')
print('saved', FIG)
