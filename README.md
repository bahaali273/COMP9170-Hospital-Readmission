# Predicting 30-Day Hospital Readmission: ML, Calibration and a Canadian Benchmark

BCIT COMP 9170 group project. Predicts all-cause 30-day readmission for diabetic inpatients
(UCI *Diabetes 130-US Hospitals*, 1999-2008), compares five models, checks whether the predicted
probabilities are trustworthy (calibration), and places the results in a Canadian context using
public CIHI readmission indicators.

Live app: https://hospital-readmission-9170.streamlit.app/

## Research questions

**Main question: how do different machine learning approaches compare when predicting 30-day hospital readmission?**

1. **How do different machine learning models compare in identifying patients who will be readmitted within 30 days?**
   *We compare logistic regression, random forest, XGBoost, a neural network (MLP) and a graph neural network
   (GraphSAGE) on the same patients, using PR-AUC with bootstrap uncertainty, and check which patient features drive
   the predictions (SHAP).*

2. **Are the predicted readmission probabilities well calibrated, and can post-hoc calibration improve them?**
   *We check whether a predicted "30% risk" really means about 30% of such patients are readmitted, and whether
   post-hoc calibration (sigmoid or isotonic) fixes it without hurting how well patients are ranked.*

3. **How does the model's precision change under the readmission base rates reported for Canada?**
   *We use CIHI's published readmission rates for Canada and Fraser Health to estimate how the model's precision would
   change at those base rates. This is a benchmark and scenario analysis, not external validation.*

## Headline results (held-out test set, n = 13,994, 8.97% readmitted within 30 days)

| Model | PR-AUC (primary) |
|---|---|
| MLP | 0.158 |
| Random Forest | 0.157 |
| XGBoost | 0.157 |
| Logistic Regression | 0.149 |
| GraphSAGE | 0.142 |

- Differences between the top models are small; discrimination is modest for all (RF ROC-AUC about 0.65).
- **Calibration:** the raw Random Forest is badly over-confident (mean predicted risk 26.5% vs 9.0% observed;
  Brier 0.113, ECE 0.176). Sigmoid (Platt) calibration fitted on the validation split fixes this
  (Brier 0.080, ECE 0.005) without changing the ranking. Isotonic is similar but slightly lowers PR-AUC.
- **Canadian benchmark (CIHI, 2024-25, risk-adjusted urgent readmission within 30 days):**
  Canada all patients 9.4%, medical patients 13.9%; Fraser Health all 9.9%, medical 14.8%.
- **Base-rate scenario:** at the same sensitivity (0.37) and specificity (0.82), precision rises from 0.17
  (UCI base rate) to 0.25-0.26 at CIHI medical-patient base rates (about 4 patients flagged per true readmission,
  versus about 6).

## Scope of generalization (please read before citing any number)

**What these results support**
- Relative comparison of five model families on one well-defined cohort.
- That an uncalibrated class-weighted Random Forest produces probabilities that do not match observed
  frequencies, and that post-hoc calibration on held-out data repairs this on the same population.
- An illustration of how precision changes with the base rate, under stated assumptions.

**What they do NOT support**
1. **Era and place.** Data are US hospital encounters from 1999-2008 (130 hospitals). Practice, coding
   (ICD-9), length of stay and discharge patterns have changed. Nothing here shows performance in
   a later period or in a Canadian hospital.
2. **Population.** Only diabetic inpatient encounters. Results do not transfer to other conditions or to
   all-patient cohorts.
3. **Cohort construction.** One encounter per patient (first by `encounter_id`; chronological order is
   not verified), which drops about 30% of encounters, including repeat patients who may be at higher
   risk. Death/hospice discharges are excluded (69,970 records kept).
4. **Outcome definition.** All-cause readmission within 30 days (`readmitted == "<30"`), not unplanned
   or diabetes-related readmission, and not the same as CIHI's *urgent* readmission.
5. **Internal evaluation only.** Train/validation/test are random splits of the same dataset. There is no
   external patient-level validation. MIMIC-IV was explored through its public demo only; the exploration was a
   dead end for this project (full access not obtained, demo too small) and is left as future work.
6. **Calibration** was fitted and assessed on a single validation/test split of the same data. It shows the
   method works in-distribution; it does not show probabilities will be calibrated at a new site or period.
   Thresholds were chosen by maximising F1 (one of many reasonable choices).
7. **CIHI is a benchmark, not validation.** The public tables are aggregate, risk-adjusted and cover a
   different outcome (urgent readmission), different population (all Canadian acute-care discharges by
   episode type) and different era (2015-16 to 2025-26). The public tables contain no age/sex values, so no
   subgroup comparison was possible. Agreement or disagreement of base rates says nothing about
   model accuracy in Canada.
8. **The base-rate scenario** assumes sensitivity and specificity stay constant when prevalence changes
   (label-shift assumption). This is unverifiable here and likely optimistic or pessimistic depending on
   case-mix. Treat it as an illustration of the arithmetic, not a forecast.
9. **Not a clinical tool.** The app and models are a research prototype and must not be used for patient care.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | Cleaning (01), MLP (02), baselines (04), comparison (05), GraphSAGE (06), bootstrap CIs |
| `models/` | Saved Random Forest (split in 3 parts) and GraphSAGE checkpoint |
| `results/` | Metrics tables and figures from the modelling notebooks |
| `Calibration_Analysis/` | Calibration and reliability analysis (`README_calibration.md` has details) |
| `CIHI_Benchmark/` | CIHI benchmark and base-rate scenario scripts and outputs |
| `figures/` | Final paper figures (reliability diagram, precision vs base rate) |
| `docs/` | Proposal PDF and paper draft (`docs/paper/`, Canadian AI 2025 template) |
| `app.py`, `src/` | Streamlit app and preprocessing code |

## Reproducing

Run everything from the repository root.

```bash
pip install -r requirements.txt
pip install scikit-learn==1.6.1       # version the saved model was trained with
# 1. Create data/processed/{train,test}_clean.csv
jupyter nbconvert --to notebook --execute --inplace notebooks/01_cleaning_condensed.ipynb  # run from notebooks/ if paths are relative
# 2. Calibration analysis
python Calibration_Analysis/calibration_analysis.py
# 3. CIHI benchmark (download the two CIHI data tables first, see below)
python CIHI_Benchmark/cihi_benchmark.py --medical <medical.xlsx> --all <all_patients.xlsx> --metrics results/calibration_metrics.csv
# 4. Paper figures
python CIHI_Benchmark/make_paper_figures.py --metrics results/calibration_metrics.csv \
    --cihi-tidy CIHI_Benchmark/outputs/cihi_benchmark_tidy.csv --calib-dir Calibration_Analysis
```

Note on RF PR-AUC: the headline value (0.1568, ROC-AUC 0.6477) is from `results/model_comparison_final.csv`
and the app. The calibration and bootstrap files, which recompute scores from the saved model, give 0.1558 / 0.6455.
The 0.001 difference is well inside the bootstrap interval (about 0.143-0.171) and changes no conclusion.

## Data sources

- UCI Machine Learning Repository, *Diabetes 130-US Hospitals for Years 1999-2008* (Strack et al., 2014).
- CIHI indicators *All Patients Readmitted to Hospital* and *Medical Patients Readmitted to Hospital*
  (data tables downloaded 2026 from cihi.ca). The raw CIHI Excel files are **not** committed; download them from
  CIHI under its terms of use. Derived aggregates are in `CIHI_Benchmark/outputs/`.
- MIMIC-IV demo (PhysioNet): exploratory EDA only (`MIMIC_(demo)_EDA.ipynb`); not a data source for any result. See Future work.

## Future work

- External patient-level validation on MIMIC-IV (needs credentialed access; the 100-patient public demo is too small).
- Re-check calibration on a later period or a different site, and with repeated or cross-validated calibration splits.
- Unplanned / diabetes-specific readmission definitions that align more closely with CIHI's urgent-readmission indicator.

## Team

- **Bahaa Al-Juboori:** advanced machine learning experiments, MLP neural networks, NVIDIA Kumo-Tabular investigation, optional GNN feasibility analysis, project coordination.
- **Jason Fakidis:** data preprocessing, feature engineering, traditional machine learning models (Logistic Regression, Random Forest, XGBoost), model evaluation.
- **Shaaz E Jahan:** probability calibration and reliability analysis, CIHI benchmark and base-rate scenario analysis, paper figures.
