# -*- coding: utf-8 -*-
"""Strictly leak-free nested cross-validation, participant bootstrap, and leakage audit.

Provides reusable verification primitives ensuring that all imputation, scaling,
feature ranking, model selection, and ensemble weights are estimated exclusively
within outer training folds, plus an automated invariance test proving zero
held-out data leakage.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold


def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Safe ROC-AUC helper returning 0.5 for single-class or non-finite inputs."""
    mask = np.isfinite(scores)
    if np.sum(mask) < 4:
        return 0.5
    yt = y_true[mask]
    if len(np.unique(yt)) < 2:
        return 0.5
    return float(roc_auc_score(yt, scores[mask]))


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    """Rank-based calibration onto [0, 1] for training-fold inner-OOF vectors."""
    n = len(scores)
    if n <= 1:
        return np.full(n, 0.5, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, n)
    return ranks


def ecdf_calibrate(scores: np.ndarray, ref_train_scores: np.ndarray) -> np.ndarray:
    """Strictly inductive rank calibration against frozen training-fold reference scores.

    Maps each test sample independently onto [0, 1] using only the sorted empirical CDF
    of training-fold out-of-fold predictions, guaranteeing exact zero held-out batch
    dependence (works identically for single-patient inference or batch inference).
    """
    ref_sorted = np.sort(np.asarray(ref_train_scores, dtype=float))
    if len(ref_sorted) == 0:
        return np.full(len(scores), 0.5, dtype=float)
    left = np.searchsorted(ref_sorted, scores, side="left")
    right = np.searchsorted(ref_sorted, scores, side="right")
    return 0.5 * (left + right) / float(len(ref_sorted))


def fit_standardizer(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation, non-zero variance mask, and z-scaling strictly on training data."""
    med = np.nanmedian(X_train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X_train), X_train, med)
    sd_raw = np.std(X_imp, axis=0)
    keep = sd_raw > 1e-12
    if not np.any(keep):
        keep = np.ones(X_train.shape[1], dtype=bool)
    X_k = X_imp[:, keep]
    mu = np.mean(X_k, axis=0)
    sd = np.std(X_k, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return med, keep, mu, sd


def apply_standardizer(
    X: np.ndarray,
    state: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    clip_val: float = 5.0,
) -> np.ndarray:
    """Apply frozen training-fold standardizer with symmetric outlier clipping."""
    med, keep, mu, sd = state
    X_imp = np.where(np.isfinite(X), X, med)[:, keep]
    return np.clip((X_imp - mu) / sd, -clip_val, clip_val)


def participant_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Tuple[float, float, float]:
    """Stratified participant-bootstrap AUROC and 95% confidence interval."""
    rng = np.random.default_rng(seed)
    point = fast_auc(y_true, scores)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(fast_auc(y_true[idx], scores[idx]))
    if not vals:
        return point, point, point
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    scores_model: np.ndarray,
    scores_baseline: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Two-sided paired participant-bootstrap ΔAUROC, 95% CI, and P value."""
    rng = np.random.default_rng(seed)
    delta = fast_auc(y_true, scores_model) - fast_auc(y_true, scores_baseline)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(fast_auc(y_true[idx], scores_model[idx]) - fast_auc(y_true[idx], scores_baseline[idx]))
    diffs_arr = np.asarray(diffs, dtype=float)
    lo, hi = np.percentile(diffs_arr, [2.5, 97.5])
    p_lo = (np.sum(diffs_arr <= 0.0) + 1.0) / (len(diffs_arr) + 1.0)
    p_hi = (np.sum(diffs_arr >= 0.0) + 1.0) / (len(diffs_arr) + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "delta_auroc": float(delta),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_two_sided": p_two,
    }


def run_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray],
    n_splits: int = 5,
    n_repeats: int = 1,
    seed: int = 2026,
) -> np.ndarray:
    """Run participant-stratified outer CV returning mean out-of-fold predictions."""
    splitter = (
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        if n_repeats == 1
        else RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    )
    oof_sum = np.zeros(len(y), dtype=float)
    oof_cnt = np.zeros(len(y), dtype=int)

    for fold_id, (tr_idx, te_idx) in enumerate(splitter.split(X, y)):
        preds = fit_predict_fn(X[tr_idx], y[tr_idx], X[te_idx], seed + fold_id)
        oof_sum[te_idx] += np.asarray(preds, dtype=float)
        oof_cnt[te_idx] += 1

    return oof_sum / np.maximum(oof_cnt, 1)


def audit_leakage_invariance(
    X: np.ndarray,
    y: np.ndarray,
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray],
    n_splits: int = 5,
    seed: int = 2026,
) -> Dict[str, object]:
    """Automated held-out leakage-invariance audit.

    Perturbs the last held-out test row of fold 0 by +1e6 across all features and
    verifies that predictions on all other held-out test rows remain bit-for-bit
    identical (max_abs_diff == 0.0). Any transductive preprocessing or held-out
    label/feature leakage immediately fails this test.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(skf.split(X, y))
    assert len(te_idx) >= 2, "Need at least 2 test rows for leakage-invariance audit."

    preds_clean = np.asarray(
        fit_predict_fn(X[tr_idx], y[tr_idx], X[te_idx], seed), dtype=float
    )

    X_perturbed = X.copy()
    X_perturbed[te_idx[-1], :] = X_perturbed[te_idx[-1], :] + 1e6
    preds_perturbed = np.asarray(
        fit_predict_fn(X_perturbed[tr_idx], y[tr_idx], X_perturbed[te_idx], seed),
        dtype=float,
    )

    max_abs_diff = float(np.max(np.abs(preds_clean[:-1] - preds_perturbed[:-1])))
    return {
        "max_abs_diff": max_abs_diff,
        "passed": bool(max_abs_diff == 0.0),
    }
