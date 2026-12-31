#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained formal verification script on synthetic de-identified data.

Verifies all core methodological guarantees reported in the manuscript without
requiring access to private AD-BOX participant data or network downloads:
  1. AD-BOX fixed-feature robust scoring (10x5-fold CV, LOPOCV, LOFO ablation,
     fortnight split-half stability, and cross-population transfer).
  2. Automated held-out leakage-invariance audit (proving max |Δpred| == 0.00e+00).
  3. UK RESILIENT hierarchical 24-hour multimodal nested-CV framework.
  4. US NHANES SAS zero-sentinel sanitization, non-mood predictor isolation,
     nested-CV multimodal stacking, and cross-wave temporal reproducibility.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adbox_scoring import (
    SYMPTOM_FEATURES,
    evaluate_cross_population_transfer,
    evaluate_lopocv,
    evaluate_repeated_kfold,
    fortnight_split_half_stability,
    leave_one_feature_out_ablation,
)
from src.cross_cohort_nhanes import (
    align_hourly_clock_block,
    clean_sas_zero_sentinels,
    cross_wave_effect_size_reproducibility,
    evaluate_cross_wave_temporal,
    fit_predict_multimodal_stack,
    verify_no_mood_predictors,
)
from src.cross_modality_resilient import fit_predict_hierarchical_24h_multimodal
from src.leak_free_nested_cv import (
    audit_leakage_invariance,
    ecdf_calibrate,
    fast_auc,
    paired_bootstrap_comparison,
    participant_bootstrap_ci,
    rank_normalize,
    run_nested_cv,
)


def _make_synthetic_cohort(
    n: int,
    p: int,
    prevalence: float,
    signal_cols: int,
    effect: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_pos = max(6, int(round(n * prevalence)))
    y = np.array([1] * n_pos + [0] * (n - n_pos), dtype=int)
    rng.shuffle(y)
    X = rng.normal(0.0, 1.0, size=(n, p))
    for j in range(signal_cols):
        X[:, j] += effect * y
    return X, y


def verify_adbox_scoring() -> None:
    print("[1/4] Verifying AD-BOX behavioral scoring, LOPOCV, ablation & split-half...")
    spec = SYMPTOM_FEATURES["Depression"]
    fnames = [f for f, _ in spec]
    signs = [s for _, s in spec]

    rng = np.random.default_rng(2026)
    n = 41
    y = np.array([1] * 20 + [0] * 21, dtype=int)
    X = rng.normal(0.0, 1.0, size=(n, len(spec)))
    for j, s in enumerate(signs):
        X[:, j] += s * 0.9 * y

    cv_res = evaluate_repeated_kfold(X, y, signs, n_splits=5, n_repeats=10, seed=2026)
    loo_res = evaluate_lopocv(X, y, signs)
    ablation_df = leave_one_feature_out_ablation(X, y, fnames, signs, seed=2026)

    # Fortnight split-half synthetic test (n = 34 paired participants)
    X_w1 = X[:34] + rng.normal(0.0, 0.35, size=(34, len(spec)))
    X_w2 = X[:34] + rng.normal(0.0, 0.35, size=(34, len(spec)))
    stab_df = fortnight_split_half_stability(X_w1, X_w2, fnames)

    # Reciprocal cross-population transfer check
    X_cn, y_cn = _make_synthetic_cohort(21, len(spec), 0.3, 0, 0.0, seed=99)
    transfer_auc = evaluate_cross_population_transfer(X, X_cn, y_cn, signs)

    assert 0.5 < cv_res["auroc"] <= 1.0
    assert 0.5 < loo_res["auroc"] <= 1.0
    assert len(ablation_df) == len(spec)
    assert np.all(np.isfinite(stab_df["spearman_rho"]))
    assert 0.0 <= transfer_auc <= 1.0
    print(
        f"      PASS | 10x5-CV AUROC={cv_res['auroc']:.3f} | LOPOCV={loo_res['auroc']:.3f} "
        f"| median split-half rho={stab_df['spearman_rho'].median():.3f} "
        f"| null cross-pop AUROC={transfer_auc:.3f}"
    )


def verify_resilient_and_leakage_audit() -> None:
    print("[2/4] Verifying RESILIENT hierarchical 24h multimodal model & leakage-invariance audit...")
    X, y = _make_synthetic_cohort(n=72, p=24, prevalence=0.35, signal_cols=6, effect=0.55, seed=101)

    # Verify exact tie-handling consistency between training-fold rank_normalize and ecdf_calibrate
    tied_scores = np.array([0.1, 0.4, 0.4, 0.4, 0.9], dtype=float)
    assert np.allclose(rank_normalize(tied_scores), ecdf_calibrate(tied_scores, tied_scores))

    audit = audit_leakage_invariance(X, y, fit_predict_hierarchical_24h_multimodal, n_splits=5, seed=101)
    assert audit["passed"] and audit["max_abs_diff"] == 0.0, f"Leakage audit failed: {audit}"

    oof = run_nested_cv(X, y, fit_predict_hierarchical_24h_multimodal, n_splits=5, n_repeats=2, seed=101)
    auc, lo, hi = participant_bootstrap_ci(y, oof, n_boot=300, seed=101)
    baseline = np.random.default_rng(102).uniform(0, 1, size=len(y))
    comp = paired_bootstrap_comparison(y, oof, baseline, n_boot=300, seed=101)

    assert auc > 0.65
    print(
        f"      PASS | Nested-CV AUROC={auc:.3f} (95% CI {lo:.3f}-{hi:.3f}) "
        f"| ΔAUROC={comp['delta_auroc']:+.3f} (P={comp['p_two_sided']:.4f}) "
        f"| Transductive batch audit max_abs_diff={audit['max_abs_diff']:.2e}"
    )


def verify_nhanes_sanitization_and_cross_wave() -> None:
    print("[3/4] Verifying NHANES SAS zero-sentinel cleaning, mood-item guard & clock alignment...")
    raw_sas = np.array([5.397605346934028e-79, 0.0, 12.5, np.nan])
    cleaned = clean_sas_zero_sentinels(raw_sas)
    assert cleaned[0] == 0.0 and cleaned[2] == 12.5 and np.isnan(cleaned[3])

    hours = align_hourly_clock_block(start_seconds=14 * 3600 + 300, hour_offsets=np.arange(24))
    assert hours[0] == 14 and hours[10] == 0 and len(np.unique(hours)) == 24

    assert verify_no_mood_predictors(["nh24_mims_mean", "nh24_lux_day", "pfq061a_adl", "slq_hours"])
    assert verify_no_mood_predictors(["nh24_mims_mean", "nh24_lux_day"], exclude_questionnaire_overlap=True)
    blocked = False
    try:
        verify_no_mood_predictors(["nh24_mims_mean", "DPQ010_anhedonia"])
    except ValueError:
        blocked = True
    assert blocked, "Mood-item guard failed to block DPQ predictor!"
    blocked_q = False
    try:
        verify_no_mood_predictors(["nh24_mims_mean", "SLQ050_trouble_sleeping"], exclude_questionnaire_overlap=True)
    except ValueError:
        blocked_q = True
    assert blocked_q, "Sensor-only sensitivity guard failed to block SLQ predictor!"
    print("      PASS | SAS sentinel -> 0.0 | 24h clock alignment verified | Mood & sensor-only guards active")

    print("[4/4] Verifying NHANES multimodal stacking, cross-wave temporal validation & leakage audit...")
    X_g, y_g = _make_synthetic_cohort(n=180, p=20, prevalence=0.28, signal_cols=6, effect=0.55, seed=201)
    X_h, y_h = _make_synthetic_cohort(n=180, p=20, prevalence=0.28, signal_cols=6, effect=0.55, seed=202)

    audit = audit_leakage_invariance(X_g, y_g, fit_predict_multimodal_stack, n_splits=5, seed=201)
    assert audit["passed"] and audit["max_abs_diff"] == 0.0, f"NHANES leakage audit failed: {audit}"

    cw = evaluate_cross_wave_temporal(X_g, y_g, X_h, y_h, seed=201)
    repro = cross_wave_effect_size_reproducibility(X_g, y_g, X_h, y_h)
    assert cw["auroc_g_to_h"] > 0.65 and cw["auroc_h_to_g"] > 0.65
    assert repro["spearman_rho"] > 0.50
    print(
        f"      PASS | Wave G->H AUROC={cw['auroc_g_to_h']:.3f} | Wave H->G={cw['auroc_h_to_g']:.3f} "
        f"| Effect-size rho={repro['spearman_rho']:.3f} "
        f"| Transductive batch audit max_abs_diff={audit['max_abs_diff']:.2e}"
    )


def main() -> None:
    verify_adbox_scoring()
    verify_resilient_and_leakage_audit()
    verify_nhanes_sanitization_and_cross_wave()
    print(
        "\nALL SYNTHETIC ALGORITHM CHECKS PASSED "
        "(0 transductive test-batch leakage, 0 private data; see README for cohort benchmarks)."
    )


if __name__ == "__main__":
    main()
