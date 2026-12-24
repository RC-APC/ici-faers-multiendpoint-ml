# endpoint scorer (deployable model bundle)

This directory contains a deployable scorer that applies the 11 frozen
endpoint classifiers to a new report. It does **not** change any frozen
result; it only packages the models for reuse.

## Files

- `endpoint_models.pkl` — the 11 serialized `HistGradientBoostingClassifier`
  models plus metadata (feature order, fixed risk-band thresholds, primary
  endpoint Platt parameters). Load with `pickle`.
- `endpoint_models_meta.json` — human-readable metadata and the verification
  table (each model's predictions on the temporal test set are bit-identical
  to `04_Code/endpoint_test_predictions.npz`).
- `score_report.py` — the scorer. Two input modes:
  1. **Clinical-summary mode**: pass `--sex --age --year --drugs
     --indications --aes` on the command line, or a CSV with these columns;
     the script builds the 28 frozen features with the same logic as the
     frozen analysis.
  2. **Feature mode**: a CSV containing all 28 frozen feature columns; the
     script uses them directly (exact research features).
- `example_reports.csv` — three example reports in clinical-summary mode.

## Usage

```bash
# single report (clinical summary)
python score_report.py --models endpoint_models.pkl \
  --sex 1 --age 64 --year 2024 \
  --drugs "nivolumab,prednisone" \
  --indications "melanoma,rheumatoid arthritis" \
  --aes "colitis,drug ineffective"

# batch from CSV, write scores
python score_report.py --models endpoint_models.pkl \
  --input example_reports.csv -o scores.csv
```

For each endpoint the scorer returns:
- `*_p` — raw probability from the frozen model;
- `*_band` — `high` / `mid` / `low`, using **fixed tertile thresholds** from
  the frozen temporal test set (see `endpoint_models_meta.json`);
- `drug_ineffective_p_platt` — Platt-calibrated probability for the primary
  endpoint (frozen calibrator a/b).

It also returns the GC-reporting stratum (`A` / `B` / `C`) derived from the
report's drugs and indications.

## Reporting-complexity-free variants (supplementary)

`model_no_n_ae.pkl` (27 features, AUC 0.7118), `model_reporting_free.pkl` (26 features,
excluding `n_ae` and `n_drugs`, AUC 0.6442), and `model_patient_prescription_only.pkl`
(25 features, additionally excluding `year`, AUC 0.6418) are frozen primary-endpoint
(`drug_ineffective`) alternatives. Each pickle holds `model`, `features`, `platt_a`,
`platt_b`, `test_auc` and `data_sha256`; build the feature matrix in the listed order and
apply `expit(platt_a * logit(p) + platt_b)` for the Platt probability. They reduce but do
not eliminate reporter-controlled dependence (outcome labels are still submitter-coded).
See Supplemental Material 9 and `../19_reporting_free_model.py`.

## Interpretation boundary

These are **report-level co-reporting classifiers** trained on FAERS
spontaneous reports. The output is the probability that a *report* with these
characteristics co-reports the outcome term — **not** the probability that a
real patient will experience the outcome, and not a calibrated individual
individual patient risk. The fixed score groups are exploratory risk-phenotype evidence
(Supplemental Material 7); exposure timing is not verified and reverse causation for
irAE terms is possible. The models are not for clinical decision-making.

## Reproducibility

Rebuild the bundle with `build_score_models.py` (in the package `04_Code/`), built from `04_fit_endpoints.py`.
It retrains with seed 42 and the frozen hyperparameters, and asserts that every
model's test-set predictions are bit-identical to the frozen
`endpoint_test_predictions.npz`.
