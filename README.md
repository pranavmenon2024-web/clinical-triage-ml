# Clinical Triage Risk Model — Phase 1

**Status: Experimental prototype / portfolio project. Not a medical device. Not clinically validated. Not for clinical use.**

## What this is

A logistic regression model that predicts ED triage urgency level (1–5, based on
the Emergency Severity Index used in real EDs) from patient vitals, using real
emergency department visit data from the CDC's 2022 NHAMCS survey.

This is the ML layer for a larger clinical decision-support prototype
(originally a rule-based Java/Spring Boot/React triage intake tool).

## Data

- Source: [NHAMCS 2022 ED Public Use File](https://www.cdc.gov/nchs/ahcd/) (CDC,
  National Center for Health Statistics)
- 16,025 total ED visit records; 10,207 usable after filtering out visits with
  unknown/blank/no-triage labels (`IMMEDR` in {-9, -8, 0, 7} excluded)
- Target: `IMMEDR` — Immediacy with which patient should be seen
  - 1 = Immediate, 2 = Emergent, 3 = Urgent, 4 = Semi-urgent, 5 = Nonurgent

## Features (Phase 1)

Vitals only: `AGE`, `TEMPF`, `PULSE`, `RESPR`, `BPSYS`, `BPDIAS`, `POPCT`, `PAINSCALE`

**Not yet included: chief complaint (`RFV1`)**. RFV1 is a reason-for-visit code
with 463 distinct values in this dataset. As a raw numeric feature it provides
no signal (confirmed empirically — see Results). Proper use requires mapping
codes to clinical categories (e.g. "cardiac," "respiratory," "musculoskeletal")
via the NHAMCS RFV classification system. **Planned for Phase 2.**

## Methodology

- 80/20 train/test split, stratified by triage level
- Missing values (3.5%–8% depending on feature) handled via:
  - Missingness indicator columns (preserves the signal that a value was
    missing, which may itself be informative — e.g. vitals not taken for
    lower-acuity visits)
  - Median imputation, fit on training data only (no leakage)
- Features standardized (StandardScaler) before logistic regression
- Two models trained for comparison: unweighted and class-weighted
  (`class_weight='balanced'`)

## Results

| Model | Accuracy | Notes |
|---|---|---|
| Majority-class baseline (always predict "Urgent") | 52.9% | Zero clinical value — never identifies high- or low-acuity cases |
| Unweighted logistic regression | 52.9% | Collapses to the baseline (92% recall on "Urgent", ~0% on rare classes) |
| Class-weighted logistic regression | 32.8% | Lower raw accuracy, but meaningfully better recall on rare/critical classes (43% recall on "Immediate" vs. 7% unweighted) |

### Why the weighted model is preferred despite lower accuracy

Accuracy is a misleading metric under severe class imbalance (52.3% of the
test set is "Urgent" or "Semi-urgent" combined; "Immediate" is only ~1.4%).
A model that always predicts the majority class scores well on accuracy while
being clinically useless — it would never flag the rare, high-stakes
"Immediate" cases. The class-weighted model trades raw accuracy for better
recall across all five classes, which is the more defensible choice for a
triage-support tool, where missing a high-acuity case is more costly than a
false alarm.

### Honest limitations

- **Vitals alone are weakly predictive** of 5-level triage (33% vs. 20% random
  chance, vs. 53% majority baseline on raw accuracy — the comparison itself is
  the finding).
- **Most prediction errors are "adjacent"** (e.g. true Urgent predicted as
  Emergent or Semi-urgent) rather than wildly off, but this has not yet been
  formally quantified.
- **Chief complaint is likely the single biggest missing signal** and is
  planned for Phase 2 via categorical encoding of RFV codes.
- **This model has not been validated against real triage nurse decisions** in
  any setting beyond this single retrospective dataset, and should not be
  interpreted as reflecting real-world triage accuracy.
- **NHAMCS is a sample of visits, not a sample of patients**, and the
  documentation itself cautions against using it for prevalence estimates;
  it is used here only as a source of realistic (vitals, triage-level) pairs
  for model training.

## Files

- `build_dataset.py` — parses raw NHAMCS fixed-width file, cleans, filters
- `train_model.py` — train/test split, imputation, scaling, model training
  and evaluation
- `clean_data.csv` — cleaned dataset (10,207 rows)
- `model.pkl`, `scaler.pkl`, `imputer.pkl` — saved model artifacts

## Planned (Phase 2)

- Categorical encoding of chief complaint (RFV1) via NHAMCS RFV groupings
- Symptom-to-differential explanation layer
- Input validity / contradiction checks
- SHAP-based feature importance / explainability
- Comparison against a tree-based model (Random Forest / HistGradientBoosting)
