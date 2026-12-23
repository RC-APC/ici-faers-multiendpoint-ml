# Analysis code manifest

Reproducible analysis code for *Report-level discrimination of multidimensional outcomes in immune checkpoint inhibitor pharmacovigilance*. All eleven endpoints are defined by exact MedDRA Preferred-Term (v17.0) dictionaries. All scripts use seed 42 throughout.

## Execution order

1. `01_extract_faers.py` — monthly openFDA drug-event extraction with resumable merge, fail-loud fetch, per-month completeness checks and normalised age fields; writes the de-identified report-level extract (`07_Analytic_Data/faers_ici_reports.jsonl` by default) and `extraction_audit.json`.
2. `02_extract_time_fields.py` — independent lookup of report time fields; writes `07_Analytic_Data/report_time_fields.jsonl` and `report_time_fields_audit.json`.
3. `03_build_features_and_calibration.py` — builds the 28-feature matrix, primary-endpoint label, temporal split, raw and Platt-calibrated predictions, out-of-fold development predictions and Platt coefficients (`frozen_artifacts.npz`); writes `audit_calibration_canonical.json`.
4. `04_fit_endpoints.py` — rebuilds all 11 exact-PT labels, retrains the primary Histogram-based gradient boosting and logistic-regression comparator, computes SHAP values, 2,000-replicate stratified bootstrap CIs and within-stratum AUCs; writes `exact_endpoint_artifacts.npz`, `endpoint_test_predictions.npz` and `exact_endpoint_results.json`.
5. `05_stratified_analysis.py` — within-stratum AUC and high-versus-low risk outcome-rate contrasts (`stratified_risk_results.json`).
6. `06_report_timing.py` — early/late co-reporting by endpoint and stratum (`timing_results.json`).
7. `07_report_timing_performance.py` — timing-band discrimination and high/low risk separation (`timing_model_performance.json`; B = 500).
8. `08_endpoint_pairwise_holm.py` — paired bootstrap of all 55 pairwise endpoint ROC-AUC differences with Holm–Bonferroni control (`endpoint_pairwise_holm.json`).
9. `09_bootstrap_primary.py` — stratified percentile bootstrap CIs for the 11 endpoint AUCs, primary PR-AUC and H1 ΔAUC (`bootstrap_corrected.json`).
10. `10_bootstrap_sensitivity.py` — direct-bootstrap CIs for sensitivity analyses S1, S3, S4, S6 and S7 (`sensitivity_bootstrap_corrected.json`).
11. `11_temporal_oof_calibration.py` — training-only S2 threshold and exploratory time-ordered out-of-fold calibration (`s2_train_threshold.json`, `temporal_oof_calibration.json`).
12. `12_grouped_split_sensitivity.py` — strict temporal duplicate-number-grouped sensitivity split S5b (`audit_s5_group_split.json`).
13. `13_calibration_audit.py`, `14_brier_audit.py`, `15_calibration_extended.py` — calibration diagnostics on frozen predictions.
14. `16_extraction_completeness_audit.py`, `17_reportid_split_audit.py` — 93-month API-total reconciliation and report-identifier / temporal-split audit.
15. `18_model_family_robustness.py` — model-family and age-imputation comparisons (`model_family_robustness.json`).
16. `19_reporting_free_model.py` — reporter-controlled-feature-free primary-endpoint variants and paired bootstrap (`reporting_free_model_results.json`).
17. `20_decision_curve.py` — decision-curve analysis (`dca_results.json`, `dca_curves.npz`).
18. `21_make_calibration_figures.py`, `22_make_dca_figure.py`, `23_make_main_figures.py`, `24_make_timing_figure.py` — figure generation (300 dpi).
19. `Scoring/build_score_models.py` — rebuilds the deployable 11-endpoint scorer (`Scoring/endpoint_models.pkl`, `endpoint_models_meta.json`).
20. `Scoring/score_report.py` — scores a single report with the deployable model bundle; see `Scoring/README_Scoring.md` and `Scoring/example_reports.csv`.

## Environment

- Python 3.13; numpy, scipy, scikit-learn, pandas, shap, matplotlib.
- Seed 42 for model fitting, cross-validation, calibrators and bootstraps (B = 2,000 unless noted).

## Path configuration

Scripts read `FAERS_ML_DIR` (repository root), `FAERS_WORK_DIR` and `FAERS_CASES_JSONL` when set; otherwise they use repository-relative defaults. Extraction and analysis share the single `FAERS_CASES_JSONL` path. Optional overrides: `FAERS_TIME_WORK_DIR`, `FAERS_IDS_FILE`, `FAERS_DCA_OUT`, `FAERS_FIGURES_DIR`.

## Reproducibility scope

Run `01_extract_faers.py` and `02_extract_time_fields.py` first to generate the de-identified report-level extract (`07_Analytic_Data/`) from the public openFDA drug-event endpoint; `03_build_features_and_calibration.py` then produces the frozen 28-feature matrix, train/test indices, OOF predictions and Platt coefficients. All 11 endpoint labels, SHAP values, S1–S7 sensitivity analyses and multiplicity control are reproducible from these scripts with seed 42. Binary model/artifact files (`.npz`, `.pkl`) are generated locally and are intentionally not committed to Git.

Expected SHA-256 of the generated `07_Analytic_Data/faers_ici_reports.jsonl`: `e4f6c2a115442fc3c76bcacd20351855e3799e0fea06e4fddaa59bccfcb3ed38`.
