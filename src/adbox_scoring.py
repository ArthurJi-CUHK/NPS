# -*- coding: utf-8 -*-
"""Specification and cross-validation of exploratory AD-BOX behavioral scores.

Implements:
  - Post-hoc exploratory 11-feature behavioral score specification for anxiety (4),
    depression (4), and apathy (3). Because these 11 features and signs were derived
    from the AD-BOX discovery cohort (n = 41), fixed-feature CV serves as an exploratory
    sensitivity analysis (optimistic upper bound) alongside the primary strictly
    leak-free nested CV (within-fold feature selection across all 124 candidates).
  - Strictly training-fold median imputation and robust median/IQR scaling
  - Repeated 10x5-fold participant-stratified CV and leave-one-participant-out CV (LOPOCV)
  - Training-fold Youden's J threshold calibration
  - Leave-one-feature-out (LOFO) ablation and fortnight split-half stability
  - Reciprocal cross-population transportability (MCI/AD <-> Cognitively Normal)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold


# Formal 11-feature specification and pre-established directional signs (+1 / -1)
SYMPTOM_FEATURES: Dict[str, List[Tuple[str, int]]] = {
    "Anxiety": [
        ("late_morning_physical_day_prevalence", +1),
        ("evening_lying_event_proportion", +1),
        ("hourly_event_time_entropy", +1),
        ("afternoon_intake_day_prevalence", +1),
    ],
    "Depression": [
        ("early_morning_standing_event_proportion", +1),
        ("day_to_day_event_count_cv", -1),
        ("late_morning_social_event_proportion", +1),
        ("early_morning_other_low_movement_day_prevalence", +1),
    ],
    "Apathy": [
        ("late_morning_lying_event_proportion", +1),
        ("early_morning_other_low_movement_event_proportion", +1),
        ("pre_noon_event_proportion", +1),
    ],
}


@dataclass(frozen=True)
class RobustScalerState:
    """Training-fold-only median and IQR scaling parameters."""

    medians: np.ndarray
    scales: np.ndarray


def fit_robust_scaler(X_train: np.ndarray) -> RobustScalerState:
    """Fit median imputation and robust IQR/SD scaling strictly on training folds."""
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X_imp = np.where(np.isfinite(X_train), X_train, medians)

    q75 = np.percentile(X_imp, 75, axis=0)
    q25 = np.percentile(X_imp, 25, axis=0)
    iqr = q75 - q25
    sd = np.std(X_imp, axis=0)
    scales = np.where(iqr > 1e-12, iqr, np.where(sd > 1e-12, sd, 1.0))
    return RobustScalerState(medians=medians, scales=scales)


def transform_behavioral_score(
    X: np.ndarray,
    signs: Sequence[int],
    state: RobustScalerState,
) -> np.ndarray:
    """Apply frozen training-fold robust scaling and compute equal-weight signed sum."""
    X_imp = np.where(np.isfinite(X), X, state.medians)
    Z = (X_imp - state.medians) / state.scales
    weights = np.asarray(signs, dtype=float)
    return Z @ weights


def youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select optimal operating threshold maximizing Youden's J on training scores."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    j = tpr - fpr
    finite = np.isfinite(thresholds)
    if np.any(finite):
        idx = np.where(finite)[0][int(np.argmax(j[finite]))]
        return float(thresholds[idx])
    return float(np.median(scores))


def evaluate_repeated_kfold(
    X: np.ndarray,
    y: np.ndarray,
    signs: Sequence[int],
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 2026,
) -> Dict[str, object]:
    """Evaluate fixed-feature additive behavioral score under repeated stratified k-fold CV."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    n = len(y)
    oof_sum = np.zeros(n, dtype=float)
    oof_cnt = np.zeros(n, dtype=int)
    fold_thresholds: List[float] = []

    for tr_idx, te_idx in rskf.split(X, y):
        state = fit_robust_scaler(X[tr_idx])
        s_tr = transform_behavioral_score(X[tr_idx], signs, state)
        s_te = transform_behavioral_score(X[te_idx], signs, state)
        fold_thresholds.append(youden_threshold(y[tr_idx], s_tr))
        oof_sum[te_idx] += s_te
        oof_cnt[te_idx] += 1

    mean_oof = oof_sum / np.maximum(oof_cnt, 1)
    return {
        "auroc": float(roc_auc_score(y, mean_oof)),
        "average_precision": float(average_precision_score(y, mean_oof)),
        "median_threshold": float(np.median(fold_thresholds)),
        "oof_scores": mean_oof,
    }


def evaluate_lopocv(
    X: np.ndarray,
    y: np.ndarray,
    signs: Sequence[int],
) -> Dict[str, object]:
    """Evaluate fixed-feature behavioral score under leave-one-participant-out CV."""
    loo = LeaveOneOut()
    oof = np.zeros(len(y), dtype=float)
    thresholds: List[float] = []

    for tr_idx, te_idx in loo.split(X):
        state = fit_robust_scaler(X[tr_idx])
        s_tr = transform_behavioral_score(X[tr_idx], signs, state)
        oof[te_idx] = transform_behavioral_score(X[te_idx], signs, state)
        thresholds.append(youden_threshold(y[tr_idx], s_tr))

    return {
        "auroc": float(roc_auc_score(y, oof)),
        "median_threshold": float(np.median(thresholds)),
        "oof_scores": oof,
    }


def leave_one_feature_out_ablation(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    signs: Sequence[int],
    seed: int = 2026,
) -> pd.DataFrame:
    """Measure ΔAUROC when removing each behavioral feature one at a time."""
    full_res = evaluate_repeated_kfold(X, y, signs, seed=seed)
    full_auc = float(full_res["auroc"])
    rows = []

    full_state = fit_robust_scaler(X)
    X_imp = np.where(np.isfinite(X), X, full_state.medians)
    Z_full = (X_imp - full_state.medians) / full_state.scales

    for j, fname in enumerate(feature_names):
        keep = [k for k in range(X.shape[1]) if k != j]
        sub_signs = [signs[k] for k in keep]
        sub_auc = float(evaluate_repeated_kfold(X[:, keep], y, sub_signs, seed=seed)["auroc"])
        nonzero_contrib = int(np.sum(np.abs(Z_full[:, j]) > 1e-12))
        rows.append(
            {
                "feature": fname,
                "direction": "+" if signs[j] > 0 else "-",
                "full_auroc": full_auc,
                "auroc_after_removal": sub_auc,
                "delta_auroc": full_auc - sub_auc,
                "nonzero_score_contribution_n": nonzero_contrib,
            }
        )
    return pd.DataFrame(rows)


def fortnight_split_half_stability(
    X_weeks_1_2: np.ndarray,
    X_weeks_3_4: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Compute within-month split-half Spearman stability (Days 1-14 vs Days 15-28)."""
    rows = []
    for j, fname in enumerate(feature_names):
        a = X_weeks_1_2[:, j]
        b = X_weeks_3_4[:, j]
        mask = np.isfinite(a) & np.isfinite(b)
        if np.sum(mask) >= 5 and np.std(a[mask]) > 1e-12 and np.std(b[mask]) > 1e-12:
            rho, pval = spearmanr(a[mask], b[mask])
        else:
            rho, pval = np.nan, np.nan
        rows.append(
            {
                "feature": fname,
                "n_paired": int(np.sum(mask)),
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "p_value": float(pval) if np.isfinite(pval) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def evaluate_cross_population_transfer(
    X_source: np.ndarray,
    X_target: np.ndarray,
    y_target: np.ndarray,
    signs: Sequence[int],
) -> float:
    """Fit scaling parameters on source cognitive subgroup and evaluate zero-touch on target."""
    state = fit_robust_scaler(X_source)
    target_scores = transform_behavioral_score(X_target, signs, state)
    return float(roc_auc_score(y_target, target_scores))
