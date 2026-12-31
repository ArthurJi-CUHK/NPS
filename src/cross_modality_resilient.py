# -*- coding: utf-8 -*-
"""Cross-modality generalization & benchmarking framework for UK RESILIENT.

Public dataset reference:
  UK RESILIENT (Zenodo DOI: 10.5281/zenodo.16755408; CC-BY-4.0)
  Older adults (n = 72; cognitively impaired ACE-III < 88, n = 29) with
  ScanWatch hourly steps/heart rate and ambient under-mattress sleep mats.

Implements:
  - Harmonized AD-BOX 14 daytime (06:00-20:00) temporal-organization feature definitions
  - Hierarchical 24-hour multimodal fusion trained strictly inside outer training folds:
      (1) Low-variance activity-volume anchor
      (2) Within-fold screened L2 logistic + linear/RBF SVM expert
      (3) Shallow RandomForest + ExtraTrees non-linear ensemble
  - Comparable baseline models (clinical covariates, flat L2/SVM, random forest)
  - Multi-month chronological split-half stability & 50-fold directional sign consistency
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from .leak_free_nested_cv import (
    apply_standardizer,
    ecdf_calibrate,
    fast_auc,
    fit_standardizer,
    rank_normalize,
)


HARMONIZED_DAYTIME_FEATURES: Tuple[str, ...] = (
    "daytime_hourly_activity_entropy",
    "day_to_day_step_count_cv",
    "pre_noon_step_fraction",
    "early_morning_active_fraction",
    "late_morning_active_fraction",
    "afternoon_active_fraction",
    "evening_active_fraction",
    "early_morning_inbed_fraction",
    "late_morning_inbed_fraction",
    "afternoon_inbed_fraction",
    "evening_inbed_fraction",
    "daytime_sedentary_fraction",
    "daytime_activity_persistence",
    "daytime_state_transition_rate",
)


def rank_features_within_fold(Z_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Rank predictors strictly inside training fold by univariate |AUROC - 0.5|."""
    scores = np.array(
        [abs(fast_auc(y_train, Z_train[:, j]) - 0.5) for j in range(Z_train.shape[1])]
    )
    scores = np.where(np.isfinite(scores), scores, 0.0)
    return np.argsort(-scores)


def fit_predict_flat_expert(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 2026,
) -> np.ndarray:
    """Comparable baseline: inner-CV tuned flat L1/L2 logistic or linear/RBF SVM."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    candidates = [
        ("l2", 0.01),
        ("l2", 0.05),
        ("l2", 0.2),
        ("l2", 1.0),
        ("l1", 0.2),
        ("l1", 0.5),
        ("svm_lin", 0.1),
        ("svm_rbf", 0.5),
    ]

    def _fit_one(Xa: np.ndarray, ya: np.ndarray, Xb: np.ndarray, kind: str, C: float) -> np.ndarray:
        st = fit_standardizer(Xa)
        Za, Zb = apply_standardizer(Xa, st), apply_standardizer(Xb, st)
        if kind in ("l1", "l2"):
            clf = LogisticRegression(
                penalty=kind, C=C, solver="liblinear",
                class_weight="balanced", max_iter=1000, random_state=seed,
            )
            clf.fit(Za, ya)
            return clf.predict_proba(Zb)[:, 1]
        kern = "linear" if kind == "svm_lin" else "rbf"
        clf = SVC(kernel=kern, C=C, class_weight="balanced", random_state=seed)
        clf.fit(Za, ya)
        raw = clf.decision_function(Zb)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))

    best_cfg, best_auc = candidates[0], -1.0
    for kind, C in candidates:
        oof = np.zeros(len(y_train), dtype=float)
        for itr, iva in inner.split(X_train, y_train):
            oof[iva] = _fit_one(X_train[itr], y_train[itr], X_train[iva], kind, C)
        a = fast_auc(y_train, oof)
        if a > best_auc:
            best_auc, best_cfg = a, (kind, C)

    return _fit_one(X_train, y_train, X_test, best_cfg[0], best_cfg[1])


def fit_predict_hierarchical_24h_multimodal(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 2026,
    anchor_cols: Sequence[int] | None = None,
) -> np.ndarray:
    """Hierarchical 24-hour multimodal framework (strictly leak-free within outer training fold).

    Fuses three complementary learners via inner-CV AUROC-weighted rank calibration:
      1. Low-variance activity-volume anchor (L2 logistic on `anchor_cols`)
      2. Within-fold screened regularized linear/SVM expert
      3. Shallow RandomForest + ExtraTrees ensemble capturing non-linear interactions

    Note: Pass explicit `anchor_cols` indices for cohort experiments; when omitted
    (e.g., synthetic unit verification), defaults to leading columns `0..min(9, n_feat)-1`.
    """
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    n_feat = X_train.shape[1]
    a_cols = list(anchor_cols) if anchor_cols is not None else list(range(min(9, n_feat)))

    def _run_anchor(Xa: np.ndarray, ya: np.ndarray, Xb: np.ndarray) -> np.ndarray:
        st = fit_standardizer(Xa[:, a_cols])
        Za, Zb = apply_standardizer(Xa[:, a_cols], st), apply_standardizer(Xb[:, a_cols], st)
        clf = LogisticRegression(
            penalty="l2", C=0.1, solver="liblinear",
            class_weight="balanced", max_iter=1000, random_state=seed,
        )
        clf.fit(Za, ya)
        return clf.predict_proba(Zb)[:, 1]

    def _run_screened_l2(Xa: np.ndarray, ya: np.ndarray, Xb: np.ndarray, k: int, C: float) -> np.ndarray:
        st = fit_standardizer(Xa)
        Za, Zb = apply_standardizer(Xa, st), apply_standardizer(Xb, st)
        idx = rank_features_within_fold(Za, ya)[: min(k, Za.shape[1])]
        clf = LogisticRegression(
            penalty="l2", C=C, solver="liblinear",
            class_weight="balanced", max_iter=1000, random_state=seed,
        )
        clf.fit(Za[:, idx], ya)
        return clf.predict_proba(Zb[:, idx])[:, 1]

    def _run_trees(Xa: np.ndarray, ya: np.ndarray, Xb: np.ndarray, s_tr: int) -> np.ndarray:
        st = fit_standardizer(Xa)
        Za, Zb = apply_standardizer(Xa, st), apply_standardizer(Xb, st)
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=4, min_samples_leaf=3,
            class_weight="balanced", n_jobs=1, random_state=s_tr,
        )
        et = ExtraTreesClassifier(
            n_estimators=100, max_depth=4, min_samples_leaf=3,
            class_weight="balanced", n_jobs=1, random_state=s_tr + 17,
        )
        rf.fit(Za, ya)
        et.fit(Za, ya)
        return 0.5 * rf.predict_proba(Zb)[:, 1] + 0.5 * et.predict_proba(Zb)[:, 1]

    # Inner-CV OOF for Anchor
    oof_anchor = np.zeros(len(y_train), dtype=float)
    for itr, iva in inner.split(X_train, y_train):
        oof_anchor[iva] = _run_anchor(X_train[itr], y_train[itr], X_train[iva])

    # Inner-CV tuning for Screened L2 Expert
    best_cfg, best_a, oof_l2 = (16, 0.1), -1.0, np.zeros(len(y_train), dtype=float)
    for k in (8, 16, 32, n_feat):
        for C in (0.02, 0.1, 0.5):
            ip = np.zeros(len(y_train), dtype=float)
            for itr, iva in inner.split(X_train, y_train):
                ip[iva] = _run_screened_l2(X_train[itr], y_train[itr], X_train[iva], k, C)
            a = fast_auc(y_train, ip)
            if a > best_a:
                best_a, best_cfg, oof_l2 = a, (k, C), ip

    # Inner-CV OOF for Shallow Trees Ensemble
    oof_tr = np.zeros(len(y_train), dtype=float)
    for itr, iva in inner.split(X_train, y_train):
        oof_tr[iva] = _run_trees(X_train[itr], y_train[itr], X_train[iva], seed)

    # Inner-CV AUROC-weighted fusion with shrinkage toward uniform weights
    aucs = np.array(
        [
            max(0.0, fast_auc(y_train, oof_anchor) - 0.5),
            max(0.0, fast_auc(y_train, oof_l2) - 0.5),
            max(0.0, fast_auc(y_train, oof_tr) - 0.5),
        ]
    )
    if np.sum(aucs) > 1e-6:
        weights = 0.5 * (aucs / np.sum(aucs)) + 0.5 * np.array([1.0 / 3.0] * 3)
    else:
        weights = np.array([1.0 / 3.0] * 3)

    p_anchor = _run_anchor(X_train, y_train, X_test)
    p_l2 = _run_screened_l2(X_train, y_train, X_test, best_cfg[0], best_cfg[1])
    p_tr = _run_trees(X_train, y_train, X_test, seed)

    return (
        weights[0] * ecdf_calibrate(p_anchor, oof_anchor)
        + weights[1] * ecdf_calibrate(p_l2, oof_l2)
        + weights[2] * ecdf_calibrate(p_tr, oof_tr)
    )


def compute_split_half_and_sign_stability(
    X_first_half: np.ndarray,
    X_second_half: np.ndarray,
    fold_coefficients: np.ndarray,
    feature_names: Sequence[str],
) -> List[Dict[str, float | str]]:
    """Compute multi-month split-half Spearman rho and outer-fold directional sign consistency."""
    results: List[Dict[str, float | str]] = []
    for j, fname in enumerate(feature_names):
        a, b = X_first_half[:, j], X_second_half[:, j]
        mask = np.isfinite(a) & np.isfinite(b)
        rho = float(spearmanr(a[mask], b[mask]).statistic) if np.sum(mask) >= 5 else np.nan
        coefs = fold_coefficients[:, j]
        pos_rate = float(np.mean(coefs >= 0.0))
        sign_consistency = max(pos_rate, 1.0 - pos_rate)
        results.append(
            {
                "feature": fname,
                "split_half_rho": rho,
                "sign_consistency": sign_consistency,
            }
        )
    return results
