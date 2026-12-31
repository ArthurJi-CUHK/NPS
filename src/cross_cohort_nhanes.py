# -*- coding: utf-8 -*-
"""Cross-cohort & cross-wave temporal generalization framework for US CDC NHANES 2011-2014.

Public dataset reference:
  US CDC NHANES Cycles G (2011-2012) and H (2013-2014)
  Files: DEMO_G/H, CFQ_G/H, DPQ_G/H, PAXHD_G/H, PAXHR_G/H, PFQ_G/H, SLQ_G/H, MCQ_G/H, BMX_G/H
  Portal: https://wwwn.cdc.gov/nchs/nhanes/

Implements:
  - SAS XPT floating-point zero-sentinel sanitization (< 1e-50 -> 0.0)
  - Exact clock-hour alignment (PAXFTIME + hourly sample offsets) & >=45 min/hour wear filter
  - Strict exclusion of all psychiatric and mood questionnaire items from predictors
  - Five-fold leak-free nested-CV stacking (rank-calibrated L2 logistic, HistGradientBoosting, ExtraTrees)
  - Zero-touch cross-wave temporal generalization (2011-2012 Cycle G <-> 2013-2014 Cycle H)
  - Cross-wave univariate effect-size reproducibility (rank-biserial correlation agreement)
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .leak_free_nested_cv import (
    apply_standardizer,
    ecdf_calibrate,
    fast_auc,
    fit_standardizer,
    rank_normalize,
)


# Strictly exclude psychiatric/mood rating instruments from all predictor matrices.
FORBIDDEN_MOOD_PREFIXES: Tuple[str, ...] = ("DPQ", "PHQ", "GAD", "GDS", "NPI")
# Optional strict sensor-only sensitivity guard: excludes sleep/functional questionnaires
# (SLQ, PFQ) whose somatic/sleep items can conceptually overlap with PHQ-9 items.
QUESTIONNAIRE_OVERLAP_PREFIXES: Tuple[str, ...] = ("SLQ", "PFQ")


def clean_sas_zero_sentinels(arr: np.ndarray, threshold: float = 1e-50) -> np.ndarray:
    """Convert SAS XPT near-zero sentinel values (~5.3976e-79) cleanly to exact 0.0."""
    out = np.asarray(arr, dtype=float).copy()
    near_zero = np.isfinite(out) & (np.abs(out) < threshold)
    out[near_zero] = 0.0
    return out


def verify_no_mood_predictors(
    feature_names: Iterable[str],
    exclude_questionnaire_overlap: bool = False,
) -> bool:
    """Assert that zero mood/psychiatric outcome variables appear in the predictor matrix.

    When `exclude_questionnaire_overlap=True`, additionally enforces sensor-only
    sensitivity isolation by rejecting `SLQ*` and `PFQ*` questionnaire predictors.
    """
    prefixes = (
        FORBIDDEN_MOOD_PREFIXES + QUESTIONNAIRE_OVERLAP_PREFIXES
        if exclude_questionnaire_overlap
        else FORBIDDEN_MOOD_PREFIXES
    )
    for col in feature_names:
        upper = str(col).upper()
        for prefix in prefixes:
            if upper.startswith(prefix):
                raise ValueError(f"Disallowed predictor variable detected ({prefix}*): {col}")
    return True


def align_hourly_clock_block(start_seconds: int, hour_offsets: np.ndarray) -> np.ndarray:
    """Map hourly PAXHR sample indices to exact 24-hour local clock hours (0..23)."""
    start_hour = int(start_seconds // 3600) % 24
    return (start_hour + np.asarray(hour_offsets, dtype=int)) % 24


def fit_predict_multimodal_stack(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 2026,
    use_gb: bool = True,
    use_et: bool = True,
) -> np.ndarray:
    """Strictly leak-free inner-3-fold tuned L2 + HistGradientBoosting + ExtraTrees stack."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    # 1. Inner-CV tuned L2 Logistic Regression
    best_c, best_lr_auc, best_lr_oof = 0.05, -1.0, np.zeros(len(y_train), dtype=float)
    for C in (0.003, 0.015, 0.06, 0.25):
        ip = np.zeros(len(y_train), dtype=float)
        for itr, iva in inner.split(X_train, y_train):
            st = fit_standardizer(X_train[itr])
            clf = LogisticRegression(
                penalty="l2", C=C, solver="liblinear",
                class_weight="balanced", max_iter=1000, random_state=seed,
            )
            clf.fit(apply_standardizer(X_train[itr], st), y_train[itr])
            ip[iva] = clf.predict_proba(apply_standardizer(X_train[iva], st))[:, 1]
        a = fast_auc(y_train, ip)
        if a > best_lr_auc:
            best_lr_auc, best_c, best_lr_oof = a, C, ip

    st_full = fit_standardizer(X_train)
    Z_tr = apply_standardizer(X_train, st_full)
    Z_te = apply_standardizer(X_test, st_full)
    lr = LogisticRegression(
        penalty="l2", C=best_c, solver="liblinear",
        class_weight="balanced", max_iter=1000, random_state=seed,
    )
    lr.fit(Z_tr, y_train)
    p_lr = lr.predict_proba(Z_te)[:, 1]
    if not use_gb:
        return p_lr

    # 2. Inner-CV tuned HistGradientBoostingClassifier
    best_gb_cfg, best_gb_auc, best_gb_oof = (3, 30, 0.03), -1.0, np.zeros(len(y_train), dtype=float)
    for md, msl, lrate in [(3, 20, 0.03), (3, 40, 0.03), (4, 30, 0.035)]:
        ip = np.zeros(len(y_train), dtype=float)
        for itr, iva in inner.split(X_train, y_train):
            pw = np.sum(y_train[itr] == 0) / max(1, np.sum(y_train[itr] == 1))
            sw = np.where(y_train[itr] == 1, pw, 1.0)
            gb = HistGradientBoostingClassifier(
                max_depth=md, min_samples_leaf=msl, learning_rate=lrate,
                max_iter=120, l2_regularization=4.0, random_state=seed,
            )
            gb.fit(X_train[itr], y_train[itr], sample_weight=sw)
            ip[iva] = gb.predict_proba(X_train[iva])[:, 1]
        a = fast_auc(y_train, ip)
        if a > best_gb_auc:
            best_gb_auc, best_gb_cfg, best_gb_oof = a, (md, msl, lrate), ip

    pw_full = np.sum(y_train == 0) / max(1, np.sum(y_train == 1))
    sw_full = np.where(y_train == 1, pw_full, 1.0)
    gb = HistGradientBoostingClassifier(
        max_depth=best_gb_cfg[0], min_samples_leaf=best_gb_cfg[1],
        learning_rate=best_gb_cfg[2], max_iter=120, l2_regularization=4.0,
        random_state=seed,
    )
    gb.fit(X_train, y_train, sample_weight=sw_full)
    p_gb = gb.predict_proba(X_test)[:, 1]

    if not use_et:
        best_w, best_auc = 0.5, -1.0
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            blend = w * rank_normalize(best_lr_oof) + (1.0 - w) * rank_normalize(best_gb_oof)
            a = fast_auc(y_train, blend)
            if a > best_auc:
                best_auc, best_w = a, w
        return best_w * ecdf_calibrate(p_lr, best_lr_oof) + (1.0 - best_w) * ecdf_calibrate(p_gb, best_gb_oof)

    # 3. ExtraTreesClassifier + inner-CV simplex stacking
    et_oof = np.zeros(len(y_train), dtype=float)
    for itr, iva in inner.split(X_train, y_train):
        st = fit_standardizer(X_train[itr])
        et_i = ExtraTreesClassifier(
            n_estimators=120, max_depth=6, min_samples_leaf=8,
            class_weight="balanced", n_jobs=1, random_state=seed,
        )
        et_i.fit(apply_standardizer(X_train[itr], st), y_train[itr])
        et_oof[iva] = et_i.predict_proba(apply_standardizer(X_train[iva], st))[:, 1]

    et = ExtraTreesClassifier(
        n_estimators=120, max_depth=6, min_samples_leaf=8,
        class_weight="balanced", n_jobs=1, random_state=seed,
    )
    et.fit(Z_tr, y_train)
    p_et = et.predict_proba(Z_te)[:, 1]

    r_lr, r_gb, r_et = rank_normalize(best_lr_oof), rank_normalize(best_gb_oof), rank_normalize(et_oof)
    best_weights, best_blend_auc = (0.4, 0.4, 0.2), -1.0
    for w1 in (0.2, 0.4, 0.6):
        for w2 in (0.2, 0.4, 0.6):
            w3 = round(1.0 - w1 - w2, 4)
            if w3 < 0.0:
                continue
            a = fast_auc(y_train, w1 * r_lr + w2 * r_gb + w3 * r_et)
            if a > best_blend_auc:
                best_blend_auc, best_weights = a, (w1, w2, w3)

    return (
        best_weights[0] * ecdf_calibrate(p_lr, best_lr_oof)
        + best_weights[1] * ecdf_calibrate(p_gb, best_gb_oof)
        + best_weights[2] * ecdf_calibrate(p_et, et_oof)
    )


def evaluate_cross_wave_temporal(
    X_wave_g: np.ndarray,
    y_wave_g: np.ndarray,
    X_wave_h: np.ndarray,
    y_wave_h: np.ndarray,
    seed: int = 2026,
) -> Dict[str, float]:
    """Zero-touch bidirectional cross-wave temporal validation (Cycle G <-> Cycle H)."""
    preds_g_to_h = fit_predict_multimodal_stack(X_wave_g, y_wave_g, X_wave_h, seed=seed)
    preds_h_to_g = fit_predict_multimodal_stack(X_wave_h, y_wave_h, X_wave_g, seed=seed + 1)
    return {
        "auroc_g_to_h": fast_auc(y_wave_h, preds_g_to_h),
        "auroc_h_to_g": fast_auc(y_wave_g, preds_h_to_g),
    }


def cross_wave_effect_size_reproducibility(
    X_wave_g: np.ndarray,
    y_wave_g: np.ndarray,
    X_wave_h: np.ndarray,
    y_wave_h: np.ndarray,
) -> Dict[str, float]:
    """Compare univariate rank-biserial effect sizes independently across survey waves."""
    rb_g = np.array([2.0 * fast_auc(y_wave_g, X_wave_g[:, j]) - 1.0 for j in range(X_wave_g.shape[1])])
    rb_h = np.array([2.0 * fast_auc(y_wave_h, X_wave_h[:, j]) - 1.0 for j in range(X_wave_h.shape[1])])
    rho, pval = spearmanr(rb_g, rb_h)
    sign_agree = float(np.mean(np.sign(rb_g) == np.sign(rb_h)))
    return {
        "spearman_rho": float(rho),
        "p_value": float(pval),
        "sign_agreement": sign_agree,
    }
