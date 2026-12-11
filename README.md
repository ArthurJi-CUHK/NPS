# AD-BOX Neuropsychiatric Symptoms (NPS) Behavioral Analysis & Verification Code

<p align="center">
  <img src="assets/adbox_scenario.png" alt="AD-BOX Privacy-by-Design Home Sensing, 24h Behavioral Rhythm, and Cross-Cohort Validation Overview" width="100%">
</p>

Formal, de-identified analytical and verification code accompanying the manuscript:

> **Unobtrusive AI-enabled home sensing reveals daily behavioral patterns associated with neuropsychiatric symptoms in dementia**

## Scope & Data Privacy

To protect participant confidentiality under institutional ethics approvals (Joint CUHK–NTEC CREC 2020.205; CUHK SBRE-20-706), **no raw or participant-level AD-BOX home-sensing, clinical, or audio-visual records are included in this repository**. Access to de-identified AD-BOX cohort data and the full production sensing pipeline is available for noncommercial academic research upon reasonable request to the corresponding authors subject to institutional governance and a formal data/code use agreement.

This repository provides clean, self-contained **formal execution modules and automated verification tests** covering the core statistical, cross-validation, cross-modality generalization, cross-wave temporal validation, feature-stability, and leakage-invariance audit procedures reported in the manuscript:

1. **AD-BOX Symptom-Specific Behavioral Scoring (`src/adbox_scoring.py`)**
   - Formal specification of the 11 time-specific behavioral features and directional signs for anxiety (4 features), depression (4 features), and apathy (3 features).
   - Training-fold-only median imputation, robust median/IQR standardization, equal-weight additive scoring, and Youden's $J$ thresholding under repeated $10 \times 5$-fold cross-validation and leave-one-participant-out cross-validation (LOPOCV).
   - Leave-one-feature-out (LOFO) ablation, fortnight split-half temporal stability (Days 1–14 vs. Days 15–28), and reciprocal cross-population transportability ($\text{MCI/AD} \leftrightarrow \text{Cognitively Normal}$).

2. **Strictly Leak-Free Nested Cross-Validation & Automated Leakage-Invariance Audit (`src/leak_free_nested_cv.py`)**
   - Outer participant-stratified CV with strictly training-fold preprocessing, inner-fold hyperparameter selection, and paired participant-bootstrap confidence intervals and two-sided $P$ values.
   - Formal held-out leakage-invariance audit (`audit_leakage_invariance`): verifies that extreme perturbations applied to held-out test rows produce an exact `0.00e+00` change in all training parameters and unaffected predictions.

3. **UK RESILIENT Cross-Modality Generalization & Benchmarking (`src/cross_modality_resilient.py`)**
   - Exact mathematical harmonization of AD-BOX's 14 daytime (06:00–20:00) temporal-organization features and 24-hour multimodal wrist-wearable + under-mattress sleep-mat feature engineering.
   - Hierarchical 24-hour multimodal framework (inner-CV AUROC-weighted fusion of a low-variance activity-volume anchor, regularized L1/L2/SVM expert, and shallow RandomForest + ExtraTrees ensemble) evaluated against comparable clinical and single-modality baselines on identical $10 \times 5$-fold nested-CV splits.
   - Multi-month chronological split-half stability and 50-fold directional sign consistency.
   - Open-access public cohort: [UK RESILIENT on Zenodo (DOI: 10.5281/zenodo.16755408)](https://doi.org/10.5281/zenodo.16755408) (CC-BY-4.0).

4. **US CDC NHANES 2011–2014 Cross-Cohort & Cross-Wave Temporal Generalization (`src/cross_cohort_nhanes.py`)**
   - SAS `.xpt` floating-point zero-sentinel cleaning (`< 1e-50 -> 0.0`), exact clock-hour alignment (`PAXFTIME`), valid-wear filtering ($\ge 45$ min/hour, $\ge 4$ valid days), and 24-hour wrist-sensor + ambient-light feature extraction.
   - Strict exclusion of all psychiatric and mood questionnaire items from ADL/sleep functional context predictors.
   - Five-fold strictly leak-free nested-CV stacking (rank-calibrated L2 logistic regression, HistGradientBoosting, ExtraTrees) and zero-touch cross-wave temporal generalization (`2011–2012 Cycle G` $\leftrightarrow$ `2013–2014 Cycle H`).
   - Open-access public cohort: [US CDC NHANES 2011–2014 (Cycles G & H)](https://wwwn.cdc.gov/nchs/nhanes/).

## Repository Layout

```text
NPS/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── adbox_scoring.py
│   ├── leak_free_nested_cv.py
│   ├── cross_modality_resilient.py
│   └── cross_cohort_nhanes.py
└── scripts/
    └── verify_pipeline.py
```

## Quick Verification (Synthetic De-Identified Demo)

```bash
python3 -m pip install -r requirements.txt
python3 scripts/verify_pipeline.py
```

`scripts/verify_pipeline.py` runs end-to-end on synthetic de-identified data (no network downloads or private cohort files required) and formally verifies:
- Training-fold-only robust scaling and repeated $10 \times 5$-fold CV / LOPOCV / LOFO ablation (`adbox_scoring.py`)
- Exact `0.00e+00` held-out leakage invariance (`leak_free_nested_cv.py`)
- Hierarchical 24-hour multimodal nested-CV pipeline and sign-consistency tracking (`cross_modality_resilient.py`)
- SAS zero-sentinel sanitization, non-mood predictor isolation, and cross-wave temporal validation (`cross_cohort_nhanes.py`)

## Summary of Published Cohort Benchmarks

| Cohort | Evaluation Design | Key Reported Performance | Feature Stability |
| --- | --- | --- | --- |
| **AD-BOX** (Hong Kong; $n = 41$ MCI/AD) | Exploratory repeated $10 \times 5$-fold CV & LOPOCV (fixed 11-feature behavioral scores) | AUROC 0.875 (anxiety), 0.914 (depression), 0.792 (apathy); clinical baselines 0.525–0.541 | Fortnight split-half ($n = 34$) |
| **UK RESILIENT** ($n = 72$; ACE-III $< 88$, $n = 29$) | Strictly leak-free $10 \times 5$-fold nested CV (cross-modality generalization) | Hierarchical 24h multimodal AUROC up to 0.756 (PHQ-9 $\ge 5$), 0.721 (GDS-15), 0.701 (GDS-3A apathy) | Multi-month split-half median $\rho = 0.861$ |
| **US CDC NHANES 2011–2014** ($n = 2{,}556$; lowest cognitive quartile $n = 638$) | Strictly leak-free 5-fold nested CV & zero-touch cross-wave temporal validation (`2011–2012` $\leftrightarrow$ `2013–2014`) | Full multimodal AUROC 0.766 (PHQ-9 $\ge 5$), 0.822 (PHQ-9 $\ge 10$), 0.720 (anhedonia); cross-wave 0.803–0.839 | Within-week median $\rho = 0.720$; cross-wave effect-size $\rho = 0.900\text{--}0.939$ |

## Contact & Governance

For noncommercial academic access to the full AD-BOX software stack or de-identified summary data inquiries, please contact the corresponding authors listed in the manuscript.
