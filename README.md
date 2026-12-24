# Report-level discrimination of multidimensional outcomes in immune checkpoint inhibitor pharmacovigilance

Reproducible analysis code for the pharmacovigilance modelling study *Report-level discrimination of multidimensional outcomes in immune checkpoint inhibitor pharmacovigilance: temporal validation, glucocorticoid-reporting strata and reporting-complexity assessment* (Ruan et al.).

Eleven report-level ICI outcomes are defined by exact reported MedDRA Preferred-Term (PT) string dictionaries from the public openFDA drug-event endpoint (FAERS, January 2019 – September 2026, 93,494 de-duplicated reports). Reporter-assigned MedDRA version tags span approximately 21.1–29.0 across the extract; no cross-version remapping was applied, and a full-cohort PT naming-stability and calendar-year-stratified audit is provided by script `25` (Supplemental Material 10). A single frozen 28-feature set is evaluated across all endpoints, with temporal validation, glucocorticoid-reporting strata (A/B/C), 2,000-replicate stratified bootstrap confidence intervals, Holm–Bonferroni control across 55 endpoint pairs, SHAP interpretation, calibration diagnostics and sensitivity analyses S1–S7.

## Repository layout

```
04_Code/                 Main analysis scripts 01–25 (run in numeric order)
04_Code/README_Manifest.md   Step-by-step execution manifest
04_Code/Scoring/         Deployable 11-endpoint scorer + example input
03_Statistics_JSON/      Compact summary statistics and audit JSON (< 0.3 MB)
```

Large binary artifacts (`*.npz`, `*.pkl`) and the de-identified report-level extract (`07_Analytic_Data/faers_ici_reports.jsonl`, ~64 MB) are **not** committed; regenerate them locally with scripts `01`–`04`. This keeps the repository lightweight and reviewable.

## Quick start

```bash
git clone https://github.com/RC-APC/ici-faers-multiendpoint-ml.git
cd ici-faers-multiendpoint-ml
export FAERS_ML_DIR="$PWD"          # repository root (optional when running from repo root)

python -m pip install -r requirements.txt
python 04_Code/01_extract_faers.py
python 04_Code/02_extract_time_fields.py
python 04_Code/03_build_features_and_calibration.py
python 04_Code/04_fit_endpoints.py
# continue in numeric order through 25_meddra_naming_stability.py; see 04_Code/README_Manifest.md
```

`02_extract_time_fields.py` expects `FAERS_IDS_FILE` to point to a JSON array of target FAERS `CASEID`s (default: `07_Analytic_Data/case_ids.json`); generate this list from the `01_extract_faers.py` output before running step 02. All scripts use seed 42.

## Environment

Python 3.13; see `requirements.txt` for the tested libraries.

## Data availability

Analyses use only publicly available FAERS data from the [openFDA drug-event endpoint](https://open.fda.gov/apis/drug/event/). The extraction scripts query this API directly and perform per-month completeness checks. No patient-identifiable information is included.

## Citation

The v1.0.0 release is permanently archived on Zenodo: https://doi.org/10.5281/zenodo.25555218 (concept DOI: https://doi.org/10.5281/zenodo.25555217). If you use this code, please cite both the associated manuscript and the archived software release; machine-readable citation metadata are provided in `CITATION.cff`.

## License

MIT — see `LICENSE`.

## Interpretation boundary

These are **report-level co-reporting classifiers** trained on spontaneous adverse-event reports. Their outputs describe the probability that a *report* with given characteristics co-records an outcome term; they are **not** individual patient risk estimates and are not intended for clinical decision-making.
