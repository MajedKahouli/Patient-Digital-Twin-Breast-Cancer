#!/usr/bin/env python
"""
21b_train_compare_drug_aware_models.py

PURPOSE
-------
Compare feature representations and classifier families for the new
drug-aware PDT utility layer using leakage-controlled nested cross-validation.

INPUTS
------
results/gating/drug_aware_utility/21a_observed_pairs/
    observed_drug_aware_pairs.parquet
    feature_manifest.json

MODELS
------
- Elastic Net logistic regression
- Extra Trees
- Histogram Gradient Boosting

FEATURE CONFIGURATIONS
----------------------
- baseline_theta_prime
- drug_aware_compact
- drug_aware_interaction
- full_mechanistic

SELECTION RULE
--------------
The baseline_theta_prime configuration is evaluated as a reference but is not
eligible to become the drug-aware winner. The winner is selected among the
three explicitly drug-aware configurations by:
1. highest mean outer-fold AUROC;
2. highest mean outer-fold AUPRC;
3. lowest mean Brier score;
4. highest drug-feature permutation sensitivity.

OUTPUTS
-------
results/gating/drug_aware_utility/21b_model_comparison/
    fold_metrics.csv
    nested_cv_summary.csv
    oof_predictions.parquet
    oof_predictions.csv
    hyperparameter_history.json
    best_configuration.json
    best_drug_aware_model.joblib
    final_training_metadata.json
    run_manifest.json

IMPORTANT
---------
Passing outcome prediction metrics does not by itself prove useful drug
ranking. After 21B, the frozen winner must still be scored across all LINCS
drugs and tested with the existing score-discrimination, Top-K, and protocol
validators.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

import importlib.util

_UTILS_PATH = Path(__file__).with_name("21b_utils.py")
if not _UTILS_PATH.exists():
    raise FileNotFoundError(
        f"Required utility module not found: {_UTILS_PATH}"
    )
_UTILS_SPEC = importlib.util.spec_from_file_location("pdt_21b_utils", _UTILS_PATH)
if _UTILS_SPEC is None or _UTILS_SPEC.loader is None:
    raise ImportError(f"Could not load utility module: {_UTILS_PATH}")
_UTILS = importlib.util.module_from_spec(_UTILS_SPEC)
sys.modules[_UTILS_SPEC.name] = _UTILS
_UTILS_SPEC.loader.exec_module(_UTILS)

from pdt_21b_utils import (
    aggregate_best_parameters,
    build_estimator_and_grid,
    calculate_metrics,
    choose_best_configuration,
    coerce_feature_frame,
    drug_sensitivity_metrics,
    fit_hyperparameter_search,
    fit_probability_calibrated_model,
    identify_drug_dependent_columns,
    load_json,
    make_outer_splits,
    save_joblib,
    save_json,
    summarize_fold_metrics,
    validate_binary_target,
)


DEFAULT_INPUT_DIR = Path(
    "results/gating/drug_aware_utility/21a_observed_pairs"
)
DEFAULT_OUTPUT_DIR = Path(
    "results/gating/drug_aware_utility/21b_model_comparison"
)

MODEL_FAMILIES = [
    "elastic_net",
    "extra_trees",
    "hist_gradient_boosting",
]

DEFAULT_CONFIGURATIONS = [
    "baseline_theta_prime",
    "drug_aware_compact",
    "drug_aware_interaction",
    "full_mechanistic",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nested-CV comparison of drug-aware PDT utility models."
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=DEFAULT_INPUT_DIR / "observed_drug_aware_pairs.parquet",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_INPUT_DIR / "feature_manifest.json",
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=DEFAULT_CONFIGURATIONS,
        default=DEFAULT_CONFIGURATIONS,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_FAMILIES,
        default=MODEL_FAMILIES,
    )
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--calibration-splits", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs used by grid search and supported estimators.",
    )
    parser.add_argument(
        "--full-search",
        action="store_true",
        help="Use the larger, slower hyperparameter grids.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace a previous 21B result directory.",
    )
    parser.add_argument(
        "--no-csv-oof",
        action="store_true",
        help="Skip the CSV copy of the OOF prediction table.",
    )
    return parser.parse_args()


def ensure_output_directory(path: Path, overwrite: bool) -> None:
    expected = [
        path / "fold_metrics.csv",
        path / "nested_cv_summary.csv",
        path / "oof_predictions.parquet",
        path / "best_configuration.json",
        path / "best_drug_aware_model.joblib",
    ]
    existing = [item for item in expected if item.exists()]
    if existing and not overwrite:
        rendered = "\n".join(str(item.resolve()) for item in existing)
        raise FileExistsError(
            "21B outputs already exist:\n"
            f"{rendered}\n"
            "Use --overwrite only when intentionally replacing the run."
        )
    path.mkdir(parents=True, exist_ok=True)


def validate_split_counts(
    y: pd.Series,
    outer_splits: int,
    inner_splits: int,
    calibration_splits: int,
) -> None:
    class_counts = y.value_counts()
    minimum = int(class_counts.min())
    required = max(outer_splits, inner_splits, calibration_splits)
    if minimum < required:
        raise ValueError(
            f"Minority class has only {minimum} rows, but {required} folds "
            "were requested."
        )


def main() -> None:
    args = parse_args()
    start_time = time.time()

    if not args.table.exists():
        raise FileNotFoundError(f"Observed-pair table not found: {args.table}")
    if not args.manifest.exists():
        raise FileNotFoundError(f"Feature manifest not found: {args.manifest}")

    ensure_output_directory(args.outdir, args.overwrite)

    print("=" * 100)
    print("21B — TRAIN AND COMPARE DRUG-AWARE PDT UTILITY MODELS")
    print("=" * 100)
    print(f"Observed pairs: {args.table.resolve()}")
    print(f"Manifest:       {args.manifest.resolve()}")
    print(f"Output:         {args.outdir.resolve()}")
    print(f"Configurations: {', '.join(args.configurations)}")
    print(f"Models:         {', '.join(args.models)}")
    print(
        f"Nested CV:      outer={args.outer_splits}, "
        f"inner={args.inner_splits}, "
        f"calibration={args.calibration_splits}"
    )
    print(f"Search mode:    {'FULL' if args.full_search else 'STANDARD'}")
    print("-" * 100)

    table = pd.read_parquet(args.table)
    manifest = load_json(args.manifest)

    label_column = manifest["label_column"]
    if label_column not in table.columns:
        raise KeyError(f"Label column is missing: {label_column}")
    if "patient_id" not in table.columns:
        raise KeyError("The observed-pair table has no patient_id column.")

    y = validate_binary_target(table[label_column])
    groups = table["patient_id"].astype(str)
    validate_split_counts(
        y=y,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        calibration_splits=args.calibration_splits,
    )

    configurations = manifest.get("feature_configurations", {})
    missing_configs = [
        config for config in args.configurations if config not in configurations
    ]
    if missing_configs:
        raise KeyError(
            "Configurations missing from feature_manifest.json: "
            + ", ".join(missing_configs)
        )

    outer_splits = make_outer_splits(
        y=y,
        groups=groups,
        n_splits=args.outer_splits,
        random_state=args.random_state,
    )

    fold_records: list[dict[str, Any]] = []
    parameter_records: list[dict[str, Any]] = []
    oof_records: list[pd.DataFrame] = []

    total_experiments = (
        len(args.configurations) * len(args.models) * len(outer_splits)
    )
    experiment_counter = 0

    for configuration_name in args.configurations:
        feature_columns = configurations[configuration_name]
        X = coerce_feature_frame(table, feature_columns)
        drug_columns = identify_drug_dependent_columns(feature_columns)

        print()
        print("#" * 100)
        print(
            f"CONFIGURATION: {configuration_name} | "
            f"features={len(feature_columns)} | "
            f"drug-dependent={len(drug_columns)}"
        )
        print("#" * 100)

        for model_name in args.models:
            print()
            print(f"MODEL: {model_name}")

            for fold_number, (train_idx, test_idx) in enumerate(
                outer_splits,
                start=1,
            ):
                experiment_counter += 1
                fold_start = time.time()
                print(
                    f"  [{experiment_counter}/{total_experiments}] "
                    f"outer fold {fold_number}/{len(outer_splits)} ...",
                    flush=True,
                )

                X_train = X.iloc[train_idx].reset_index(drop=True)
                X_test = X.iloc[test_idx].reset_index(drop=True)
                y_train = y.iloc[train_idx].reset_index(drop=True)
                y_test = y.iloc[test_idx].reset_index(drop=True)
                groups_train = groups.iloc[train_idx].reset_index(drop=True)

                search = fit_hyperparameter_search(
                    X=X_train,
                    y=y_train,
                    groups=groups_train,
                    model_name=model_name,
                    inner_splits=args.inner_splits,
                    random_state=args.random_state + fold_number,
                    n_jobs=args.n_jobs,
                    full_search=args.full_search,
                )

                calibrated_model = fit_probability_calibrated_model(
                    best_estimator=search.best_estimator_,
                    X=X_train,
                    y=y_train,
                    groups=groups_train,
                    feature_columns=feature_columns,
                    model_name=model_name,
                    configuration_name=configuration_name,
                    calibration_splits=args.calibration_splits,
                    random_state=args.random_state + 1000 + fold_number,
                    metadata={
                        "outer_fold": fold_number,
                        "best_params": search.best_params_,
                        "best_inner_auroc": float(search.best_score_),
                    },
                )

                test_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
                metrics = calculate_metrics(y_test, test_probabilities)
                sensitivity = drug_sensitivity_metrics(
                    model=calibrated_model,
                    X=X_test,
                    drug_dependent_columns=drug_columns,
                    random_state=args.random_state + 2000 + fold_number,
                )

                elapsed = time.time() - fold_start
                fold_record = {
                    "configuration": configuration_name,
                    "model": model_name,
                    "outer_fold": fold_number,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "positive_rate_train": float(y_train.mean()),
                    "positive_rate_test": float(y_test.mean()),
                    "n_features": int(len(feature_columns)),
                    "n_drug_dependent_features": int(len(drug_columns)),
                    "best_inner_auroc": float(search.best_score_),
                    "elapsed_seconds": float(elapsed),
                    **metrics,
                    **sensitivity,
                }
                fold_records.append(fold_record)

                parameter_records.append(
                    {
                        "configuration": configuration_name,
                        "model": model_name,
                        "outer_fold": fold_number,
                        "best_inner_auroc": float(search.best_score_),
                        "best_params": search.best_params_,
                    }
                )

                identity_columns = [
                    column
                    for column in [
                        "patient_id",
                        "drug",
                        "drug_key",
                        label_column,
                    ]
                    if column in table.columns
                ]
                fold_oof = table.iloc[test_idx][identity_columns].copy()
                fold_oof["configuration"] = configuration_name
                fold_oof["model"] = model_name
                fold_oof["outer_fold"] = fold_number
                fold_oof["predicted_probability"] = test_probabilities
                oof_records.append(fold_oof)

                print(
                    "      "
                    f"AUROC={metrics['auroc']:.4f} | "
                    f"AUPRC={metrics['auprc']:.4f} | "
                    f"Brier={metrics['brier']:.4f} | "
                    "drug Δ="
                    f"{sensitivity['drug_permutation_mean_abs_delta']:.6f} | "
                    f"{elapsed:.1f}s"
                )

    fold_metrics = pd.DataFrame(fold_records)
    fold_metrics_path = args.outdir / "fold_metrics.csv"
    fold_metrics.to_csv(fold_metrics_path, index=False)

    summary = summarize_fold_metrics(fold_metrics)
    summary = summary.sort_values(
        ["auroc_mean", "auprc_mean"],
        ascending=[False, False],
    ).reset_index(drop=True)
    summary_path = args.outdir / "nested_cv_summary.csv"
    summary.to_csv(summary_path, index=False)

    oof = pd.concat(oof_records, ignore_index=True)
    oof_path = args.outdir / "oof_predictions.parquet"
    oof.to_parquet(oof_path, index=False)
    if not args.no_csv_oof:
        oof.to_csv(args.outdir / "oof_predictions.csv", index=False)

    parameters_path = args.outdir / "hyperparameter_history.json"
    save_json({"records": parameter_records}, parameters_path)

    winner = choose_best_configuration(
        summary,
        exclude_configurations=("baseline_theta_prime",),
    )
    winner_configuration = str(winner["configuration"])
    winner_model = str(winner["model"])

    selected_params = aggregate_best_parameters(
        fold_parameter_records=parameter_records,
        configuration=winner_configuration,
        model_name=winner_model,
    )

    winner_feature_columns = configurations[winner_configuration]
    X_winner = coerce_feature_frame(table, winner_feature_columns)
    winner_drug_columns = identify_drug_dependent_columns(
        winner_feature_columns
    )

    base_estimator, _ = build_estimator_and_grid(
        model_name=winner_model,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        full_search=args.full_search,
    )
    base_estimator.set_params(**selected_params)

    print()
    print("=" * 100)
    print("TRAINING FINAL WINNER ON ALL OBSERVED PAIRS")
    print("=" * 100)
    print(f"Configuration: {winner_configuration}")
    print(f"Model:         {winner_model}")
    print(f"Features:      {len(winner_feature_columns)}")
    print(f"Parameters:    {selected_params}")

    final_model = fit_probability_calibrated_model(
        best_estimator=base_estimator,
        X=X_winner,
        y=y.reset_index(drop=True),
        groups=groups.reset_index(drop=True),
        feature_columns=winner_feature_columns,
        model_name=winner_model,
        configuration_name=winner_configuration,
        calibration_splits=args.calibration_splits,
        random_state=args.random_state + 9000,
        metadata={
            "selected_from_nested_cv": True,
            "selected_params": selected_params,
            "training_rows": int(len(table)),
            "label_column": label_column,
            "patient_group_column": "patient_id",
            "drug_dependent_columns": winner_drug_columns,
        },
    )

    final_model_path = args.outdir / "best_drug_aware_model.joblib"
    save_joblib(final_model, final_model_path)

    best_payload = {
        "selection_policy": {
            "eligible_configurations": [
                configuration
                for configuration in args.configurations
                if configuration != "baseline_theta_prime"
            ],
            "excluded_reference_configuration": "baseline_theta_prime",
            "sort_order": [
                "auroc_mean descending",
                "auprc_mean descending",
                "brier_mean ascending",
                "drug_permutation_mean_abs_delta_mean descending",
            ],
        },
        "winner": {
            key: (
                float(value)
                if isinstance(value, (np.floating, float))
                else int(value)
                if isinstance(value, (np.integer,))
                else value
            )
            for key, value in winner.to_dict().items()
        },
        "selected_hyperparameters": selected_params,
        "feature_columns": winner_feature_columns,
        "drug_dependent_columns": winner_drug_columns,
        "model_file": str(final_model_path.resolve()),
    }
    save_json(best_payload, args.outdir / "best_configuration.json")

    final_metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "table": str(args.table.resolve()),
        "manifest": str(args.manifest.resolve()),
        "rows": int(len(table)),
        "patients": int(groups.nunique()),
        "positive_rate": float(y.mean()),
        "winner_configuration": winner_configuration,
        "winner_model": winner_model,
        "winner_feature_count": int(len(winner_feature_columns)),
        "winner_drug_feature_count": int(len(winner_drug_columns)),
        "selected_hyperparameters": selected_params,
        "calibration": (
            "Group-safe inner out-of-fold base probabilities followed by "
            "one-dimensional logistic/Platt calibration."
        ),
        "warning": (
            "Outcome performance and permutation sensitivity do not establish "
            "successful all-drug ranking. Run 21D and the existing "
            "score-discrimination, Top-K and protocol validators."
        ),
    }
    save_json(
        final_metadata,
        args.outdir / "final_training_metadata.json",
    )

    run_manifest = {
        "script": Path(__file__).name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "arguments": vars(args),
        "configurations": args.configurations,
        "models": args.models,
        "total_outer_fit_experiments": int(total_experiments),
        "elapsed_minutes": float((time.time() - start_time) / 60.0),
        "outputs": {
            "fold_metrics": str(fold_metrics_path.resolve()),
            "summary": str(summary_path.resolve()),
            "oof_predictions": str(oof_path.resolve()),
            "best_configuration": str(
                (args.outdir / "best_configuration.json").resolve()
            ),
            "best_model": str(final_model_path.resolve()),
        },
    }
    save_json(run_manifest, args.outdir / "run_manifest.json")

    print()
    print("-" * 100)
    print("NESTED-CV SUMMARY")
    print("-" * 100)
    display_columns = [
        "configuration",
        "model",
        "auroc_mean",
        "auprc_mean",
        "brier_mean",
        "ece_10_mean",
        "drug_permutation_mean_abs_delta_mean",
    ]
    print(summary[display_columns].to_string(index=False))
    print()
    print("=" * 100)
    print("SELECTED DRUG-AWARE WINNER")
    print("=" * 100)
    print(f"Configuration: {winner_configuration}")
    print(f"Model:         {winner_model}")
    print(f"Mean AUROC:    {float(winner['auroc_mean']):.4f}")
    print(f"Mean AUPRC:    {float(winner['auprc_mean']):.4f}")
    print(f"Mean Brier:    {float(winner['brier_mean']):.4f}")
    print(
        "Drug Δ:       "
        f"{float(winner['drug_permutation_mean_abs_delta_mean']):.6f}"
    )
    print("-" * 100)
    print(f"[OK] {fold_metrics_path.resolve()}")
    print(f"[OK] {summary_path.resolve()}")
    print(f"[OK] {oof_path.resolve()}")
    print(f"[OK] {final_model_path.resolve()}")
    print(
        f"[OK] {(args.outdir / 'best_configuration.json').resolve()}"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
