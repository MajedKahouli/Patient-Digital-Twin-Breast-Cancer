#!/usr/bin/env python
"""
21b_utils.py

Reusable utilities for nested, leakage-controlled comparison of drug-aware
Patient Digital Twin (PDT) utility models.

The utilities intentionally separate:
1. feature-block loading;
2. grouped/stratified cross-validation;
3. preprocessing and estimator construction;
4. nested hyperparameter selection;
5. group-safe probability calibration;
6. outcome and drug-sensitivity metrics.

The probability calibrator uses out-of-fold predictions generated only from
the outer-training partition. This avoids fitting the calibrator on outer-test
patients and remains group-safe when several rows belong to the same patient.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
EPS = 1e-7


@dataclass
class ProbabilityCalibratedModel:
    """
    Serializable wrapper around a fitted base estimator and a fitted
    one-dimensional logistic calibrator.

    The calibrator receives the logit of the base probability.
    """
    base_estimator: BaseEstimator
    calibrator: LogisticRegression | None
    feature_columns: list[str]
    model_name: str
    configuration_name: str
    metadata: dict[str, Any]

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        raw = self.base_estimator.predict_proba(X)[:, 1]
        raw = np.clip(raw, EPS, 1.0 - EPS)

        if self.calibrator is None:
            positive = raw
        else:
            logits = np.log(raw / (1.0 - raw)).reshape(-1, 1)
            positive = self.calibrator.predict_proba(logits)[:, 1]

        positive = np.clip(positive, EPS, 1.0 - EPS)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def validate_binary_target(y: pd.Series) -> pd.Series:
    converted = pd.to_numeric(y, errors="coerce")
    if converted.isna().any():
        raise ValueError("The outcome label contains missing or non-numeric values.")

    unique = sorted(converted.unique().tolist())
    if unique != [0, 1]:
        raise ValueError(f"Expected binary labels [0, 1], found {unique}.")
    return converted.astype(int)


def validate_feature_columns(
    table: pd.DataFrame,
    feature_columns: Iterable[str],
) -> list[str]:
    columns = list(feature_columns)
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise KeyError(
            "Feature columns are absent from the observed-pair table: "
            + ", ".join(missing[:20])
        )
    if not columns:
        raise ValueError("Feature configuration is empty.")
    return columns


def coerce_feature_frame(
    table: pd.DataFrame,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    columns = validate_feature_columns(table, feature_columns)
    frame = table.loc[:, columns].copy()

    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    entirely_missing = frame.columns[frame.isna().all()].tolist()
    if entirely_missing:
        raise ValueError(
            "The following features are entirely missing after numeric coercion: "
            + ", ".join(entirely_missing[:20])
        )
    return frame


def make_outer_splits(
    y: pd.Series,
    groups: pd.Series,
    n_splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Use StratifiedGroupKFold when available. Since older sklearn versions may
    not expose it, fall back to a deterministic greedy patient-level splitter.
    """
    try:
        from sklearn.model_selection import StratifiedGroupKFold

        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        return list(splitter.split(np.zeros(len(y)), y, groups))
    except (ImportError, TypeError):
        return _greedy_stratified_group_splits(
            y=np.asarray(y),
            groups=np.asarray(groups),
            n_splits=n_splits,
            random_state=random_state,
        )


def _greedy_stratified_group_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Deterministic fallback that assigns complete groups to folds while
    approximately balancing positive counts and fold sizes.
    """
    rng = np.random.default_rng(random_state)
    unique_groups = np.unique(groups)
    group_stats: list[tuple[Any, int, int]] = []

    for group in unique_groups:
        mask = groups == group
        group_stats.append((group, int(mask.sum()), int(y[mask].sum())))

    rng.shuffle(group_stats)
    group_stats.sort(key=lambda item: (item[2], item[1]), reverse=True)

    fold_groups: list[list[Any]] = [[] for _ in range(n_splits)]
    fold_n = np.zeros(n_splits, dtype=float)
    fold_pos = np.zeros(n_splits, dtype=float)

    target_n = len(y) / n_splits
    target_pos = y.sum() / n_splits

    for group, n_rows, n_pos in group_stats:
        scores = []
        for fold_idx in range(n_splits):
            projected_n = fold_n[fold_idx] + n_rows
            projected_pos = fold_pos[fold_idx] + n_pos
            score = (
                abs(projected_n - target_n) / max(target_n, 1.0)
                + abs(projected_pos - target_pos) / max(target_pos, 1.0)
            )
            scores.append(score)

        chosen = int(np.argmin(scores))
        fold_groups[chosen].append(group)
        fold_n[chosen] += n_rows
        fold_pos[chosen] += n_pos

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for held_out_groups in fold_groups:
        test_mask = np.isin(groups, held_out_groups)
        train_idx = np.flatnonzero(~test_mask)
        test_idx = np.flatnonzero(test_mask)
        splits.append((train_idx, test_idx))

    return splits


def make_inner_splitter(
    y: pd.Series,
    groups: pd.Series,
    n_splits: int,
    random_state: int,
):
    """
    If every group occurs once, ordinary stratification is exactly equivalent
    to patient-grouped stratification and is faster. Otherwise use GroupKFold.
    """
    if pd.Series(groups).duplicated().any():
        return GroupKFold(n_splits=n_splits), True

    return (
        StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        ),
        False,
    )


def build_estimator_and_grid(
    model_name: str,
    random_state: int,
    n_jobs: int,
    full_search: bool,
) -> tuple[Pipeline, dict[str, list[Any]]]:
    model_name = model_name.lower()

    if model_name == "elastic_net":
        estimator = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            class_weight="balanced",
            max_iter=10000,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", estimator),
            ]
        )
        if full_search:
            grid = {
                "model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
                "model__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
            }
        else:
            grid = {
                "model__C": [0.03, 0.1, 0.3, 1.0, 3.0],
                "model__l1_ratio": [0.0, 0.5, 1.0],
            }
        return pipeline, grid

    if model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            class_weight="balanced",
            random_state=random_state,
            n_jobs=n_jobs,
        )
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator),
            ]
        )
        if full_search:
            grid = {
                "model__n_estimators": [500, 800],
                "model__max_features": ["sqrt", 0.3, 0.6],
                "model__min_samples_leaf": [2, 3, 5, 8],
                "model__max_depth": [None, 8, 16],
            }
        else:
            grid = {
                "model__n_estimators": [500],
                "model__max_features": ["sqrt", 0.5],
                "model__min_samples_leaf": [2, 5],
                "model__max_depth": [None, 12],
            }
        return pipeline, grid

    if model_name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=True,
            random_state=random_state,
        )
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator),
            ]
        )
        if full_search:
            grid = {
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__max_iter": [200, 400],
                "model__max_leaf_nodes": [7, 15, 31],
                "model__min_samples_leaf": [10, 20, 30],
                "model__l2_regularization": [0.0, 0.1, 1.0],
            }
        else:
            grid = {
                "model__learning_rate": [0.03, 0.08],
                "model__max_iter": [250],
                "model__max_leaf_nodes": [7, 15],
                "model__min_samples_leaf": [15, 30],
                "model__l2_regularization": [0.0, 0.5],
            }
        return pipeline, grid

    raise ValueError(f"Unsupported model family: {model_name}")


def fit_hyperparameter_search(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    model_name: str,
    inner_splits: int,
    random_state: int,
    n_jobs: int,
    full_search: bool,
) -> GridSearchCV:
    estimator, grid = build_estimator_and_grid(
        model_name=model_name,
        random_state=random_state,
        n_jobs=n_jobs,
        full_search=full_search,
    )
    splitter, uses_groups = make_inner_splitter(
        y=y,
        groups=groups,
        n_splits=inner_splits,
        random_state=random_state,
    )

    search = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        scoring="roc_auc",
        cv=splitter,
        n_jobs=n_jobs,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )

    if uses_groups:
        search.fit(X, y, groups=groups)
    else:
        search.fit(X, y)
    return search


def group_safe_oof_probabilities(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int,
    random_state: int,
) -> np.ndarray:
    splitter, uses_groups = make_inner_splitter(
        y=y,
        groups=groups,
        n_splits=n_splits,
        random_state=random_state,
    )
    oof = np.full(len(y), np.nan, dtype=float)

    if uses_groups:
        splits = splitter.split(X, y, groups)
    else:
        splits = splitter.split(X, y)

    for train_idx, valid_idx in splits:
        fitted = clone(estimator)
        fitted.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[valid_idx] = fitted.predict_proba(X.iloc[valid_idx])[:, 1]

    if np.isnan(oof).any():
        raise RuntimeError("Calibration OOF predictions contain missing values.")
    return np.clip(oof, EPS, 1.0 - EPS)


def fit_probability_calibrated_model(
    best_estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    feature_columns: list[str],
    model_name: str,
    configuration_name: str,
    calibration_splits: int,
    random_state: int,
    metadata: dict[str, Any] | None = None,
) -> ProbabilityCalibratedModel:
    oof_raw = group_safe_oof_probabilities(
        estimator=best_estimator,
        X=X,
        y=y,
        groups=groups,
        n_splits=calibration_splits,
        random_state=random_state,
    )

    calibrator: LogisticRegression | None
    if np.unique(y).size < 2:
        calibrator = None
    else:
        logits = np.log(oof_raw / (1.0 - oof_raw)).reshape(-1, 1)
        calibrator = LogisticRegression(
            penalty=None,
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state,
        )
        try:
            calibrator.fit(logits, y)
        except (TypeError, ValueError):
            # Compatibility with sklearn versions that expect "none".
            calibrator = LogisticRegression(
                penalty="none",
                solver="lbfgs",
                max_iter=2000,
                random_state=random_state,
            )
            calibrator.fit(logits, y)

    final_base = clone(best_estimator)
    final_base.fit(X, y)

    return ProbabilityCalibratedModel(
        base_estimator=final_base,
        calibrator=calibrator,
        feature_columns=list(feature_columns),
        model_name=model_name,
        configuration_name=configuration_name,
        metadata=metadata or {},
    )


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right == 1.0:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)

        if not mask.any():
            continue

        confidence = probabilities[mask].mean()
        accuracy = y_true[mask].mean()
        ece += mask.mean() * abs(confidence - accuracy)

    return float(ece)


def calculate_metrics(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray,
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(probabilities).astype(float), EPS, 1.0 - EPS)

    metrics = {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece_10": expected_calibration_error(y, p, n_bins=10),
        "mean_probability": float(p.mean()),
        "probability_sd": float(p.std(ddof=0)),
    }
    return metrics


def identify_drug_dependent_columns(
    feature_columns: Iterable[str],
) -> list[str]:
    prefixes = (
        "DELTA__",
        "GATE__",
        "EFFECTIVE_DELTA__",
        "THETA_PRIME__",
        "INTERACTION__",
    )
    return [
        column
        for column in feature_columns
        if column.startswith(prefixes)
    ]


def permute_drug_features(
    X: pd.DataFrame,
    drug_dependent_columns: Iterable[str],
    random_state: int,
) -> pd.DataFrame:
    columns = list(drug_dependent_columns)
    if not columns:
        return X.copy()

    rng = np.random.default_rng(random_state)
    order = rng.permutation(len(X))
    shuffled = X.copy()
    shuffled.loc[:, columns] = X.iloc[order][columns].to_numpy()
    return shuffled


def drug_sensitivity_metrics(
    model: ProbabilityCalibratedModel,
    X: pd.DataFrame,
    drug_dependent_columns: Iterable[str],
    random_state: int,
) -> dict[str, float]:
    columns = list(drug_dependent_columns)
    original = model.predict_proba(X)[:, 1]

    if not columns:
        return {
            "drug_feature_count": 0,
            "drug_permutation_mean_abs_delta": 0.0,
            "drug_permutation_median_abs_delta": 0.0,
            "drug_permutation_max_abs_delta": 0.0,
            "drug_permutation_correlation": 1.0,
        }

    shuffled_X = permute_drug_features(
        X=X,
        drug_dependent_columns=columns,
        random_state=random_state,
    )
    shuffled = model.predict_proba(shuffled_X)[:, 1]
    absolute_delta = np.abs(original - shuffled)

    if np.std(original) <= EPS or np.std(shuffled) <= EPS:
        correlation = np.nan
    else:
        correlation = float(np.corrcoef(original, shuffled)[0, 1])

    return {
        "drug_feature_count": int(len(columns)),
        "drug_permutation_mean_abs_delta": float(absolute_delta.mean()),
        "drug_permutation_median_abs_delta": float(np.median(absolute_delta)),
        "drug_permutation_max_abs_delta": float(absolute_delta.max()),
        "drug_permutation_correlation": correlation,
    }


def summarize_fold_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "auroc",
        "auprc",
        "brier",
        "log_loss",
        "ece_10",
        "mean_probability",
        "probability_sd",
        "drug_permutation_mean_abs_delta",
        "drug_permutation_median_abs_delta",
        "drug_permutation_max_abs_delta",
        "drug_permutation_correlation",
    ]

    records: list[dict[str, Any]] = []
    group_columns = ["configuration", "model"]
    for keys, group in fold_metrics.groupby(group_columns, dropna=False):
        record: dict[str, Any] = {
            "configuration": keys[0],
            "model": keys[1],
            "n_outer_folds": int(len(group)),
        }

        for metric in metric_columns:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce")
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_sd"] = float(values.std(ddof=1))
            record[f"{metric}_median"] = float(values.median())

        records.append(record)

    return pd.DataFrame(records)


def choose_best_configuration(
    summary: pd.DataFrame,
    exclude_configurations: Iterable[str] = ("baseline_theta_prime",),
) -> pd.Series:
    excluded = set(exclude_configurations)
    eligible = summary.loc[
        ~summary["configuration"].isin(excluded)
    ].copy()

    if eligible.empty:
        raise RuntimeError("No eligible drug-aware model configurations remain.")

    eligible = eligible.sort_values(
        by=[
            "auroc_mean",
            "auprc_mean",
            "brier_mean",
            "drug_permutation_mean_abs_delta_mean",
        ],
        ascending=[False, False, True, False],
    )
    return eligible.iloc[0]


def aggregate_best_parameters(
    fold_parameter_records: list[dict[str, Any]],
    configuration: str,
    model_name: str,
) -> dict[str, Any]:
    """
    Select the most frequently chosen parameter dictionary across outer folds.
    Ties are resolved by the highest mean inner-CV score.
    """
    subset = [
        record
        for record in fold_parameter_records
        if record["configuration"] == configuration
        and record["model"] == model_name
    ]
    if not subset:
        raise RuntimeError(
            f"No hyperparameter records for {configuration}/{model_name}."
        )

    buckets: dict[str, dict[str, Any]] = {}
    for record in subset:
        key = json.dumps(record["best_params"], sort_keys=True)
        bucket = buckets.setdefault(
            key,
            {
                "params": record["best_params"],
                "count": 0,
                "scores": [],
            },
        )
        bucket["count"] += 1
        bucket["scores"].append(record["best_inner_auroc"])

    ranked = sorted(
        buckets.values(),
        key=lambda item: (
            item["count"],
            float(np.mean(item["scores"])),
        ),
        reverse=True,
    )
    return ranked[0]["params"]


def save_joblib(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
