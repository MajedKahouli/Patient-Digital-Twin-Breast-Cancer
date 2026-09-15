#!/usr/bin/env python
"""
21c_fit_export_two_finalists.py

Fit/export the two 21B finalists on all observed patient-drug pairs:
  1) baseline_theta_prime + Elastic Net
  2) drug_aware_compact + Elastic Net

No final winner is selected here. The models are exported for 21D all-drug
within-patient discrimination.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_21A = Path("results/gating/drug_aware_utility/21a_observed_pairs")
DEFAULT_21B = Path("results/gating/drug_aware_utility/21b_model_comparison")
DEFAULT_OUT = Path("results/gating/drug_aware_utility/21c_two_finalists")

FINALISTS = [
    ("baseline_theta_prime", "elastic_net"),
    ("drug_aware_compact", "elastic_net"),
]


def load_utils():
    path = Path(__file__).with_name("21b_utils.py")
    if not path.exists():
        raise FileNotFoundError(
            f"Required utility module must be beside 21C: {path}"
        )
    spec = importlib.util.spec_from_file_location("pdt_21b_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


U = load_utils()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--table",
        type=Path,
        default=DEFAULT_21A / "observed_drug_aware_pairs.parquet",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_21A / "feature_manifest.json",
    )
    p.add_argument(
        "--hyperparameters",
        type=Path,
        default=DEFAULT_21B / "hyperparameter_history.json",
    )
    p.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_21B / "nested_cv_summary.csv",
    )
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--calibration-splits", type=int, default=4)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def ensure_outputs(outdir, overwrite):
    expected = [
        outdir / "baseline_theta_prime_elastic_net.joblib",
        outdir / "drug_aware_compact_elastic_net.joblib",
        outdir / "finalists_manifest.json",
        outdir / "finalist_training_summary.csv",
    ]
    existing = [p for p in expected if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "21C outputs already exist:\n"
            + "\n".join(str(p.resolve()) for p in existing)
            + "\nUse --overwrite only if replacement is intentional."
        )
    outdir.mkdir(parents=True, exist_ok=True)


def main():
    args = parse_args()
    for p in [args.table, args.manifest, args.hyperparameters, args.summary]:
        if not p.exists():
            raise FileNotFoundError(p.resolve())

    ensure_outputs(args.outdir, args.overwrite)

    print("=" * 96)
    print("21C — FIT AND EXPORT TWO FINALIST PDT MODELS")
    print("=" * 96)

    table = pd.read_parquet(args.table)
    manifest = U.load_json(args.manifest)
    hp = U.load_json(args.hyperparameters)
    cv_summary = pd.read_csv(args.summary)

    label = manifest["label_column"]
    y = U.validate_binary_target(table[label]).reset_index(drop=True)
    groups = table["patient_id"].astype(str).reset_index(drop=True)
    records = hp.get("records", [])
    if not records:
        raise RuntimeError("No 21B hyperparameter records found.")

    exported = []
    training_rows = []

    for config, model_name in FINALISTS:
        print("-" * 96)
        print(f"Finalist: {config} + {model_name}")

        feature_cols = manifest["feature_configurations"][config]
        X = U.coerce_feature_frame(table, feature_cols).reset_index(drop=True)

        params = U.aggregate_best_parameters(
            records,
            configuration=config,
            model_name=model_name,
        )

        base, _ = U.build_estimator_and_grid(
            model_name=model_name,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            full_search=False,
        )
        base.set_params(**params)

        fitted = U.fit_probability_calibrated_model(
            best_estimator=base,
            X=X,
            y=y,
            groups=groups,
            feature_columns=feature_cols,
            model_name=model_name,
            configuration_name=config,
            calibration_splits=args.calibration_splits,
            random_state=args.random_state + 5000,
            metadata={
                "stage": "21c",
                "selected_params": params,
                "training_rows": int(len(table)),
                "training_patients": int(groups.nunique()),
                "label_column": label,
            },
        )

        model_path = args.outdir / f"{config}_{model_name}.joblib"
        U.save_joblib(fitted, model_path)

        row = cv_summary.loc[
            (cv_summary["configuration"] == config)
            & (cv_summary["model"] == model_name)
        ]
        if row.empty:
            raise RuntimeError(f"No 21B summary row for {config}/{model_name}")
        row = row.iloc[0]
        drug_cols = U.identify_drug_dependent_columns(feature_cols)

        exported.append(
            {
                "configuration": config,
                "model": model_name,
                "model_file": str(model_path.resolve()),
                "feature_columns": feature_cols,
                "drug_dependent_columns": drug_cols,
                "selected_hyperparameters": params,
                "nested_cv": {
                    "auroc_mean": float(row["auroc_mean"]),
                    "auprc_mean": float(row["auprc_mean"]),
                    "brier_mean": float(row["brier_mean"]),
                    "ece_10_mean": float(row["ece_10_mean"]),
                    "drug_permutation_mean_abs_delta_mean": float(
                        row["drug_permutation_mean_abs_delta_mean"]
                    ),
                },
            }
        )

        training_rows.append(
            {
                "configuration": config,
                "model": model_name,
                "n_features": len(feature_cols),
                "n_drug_dependent_features": len(drug_cols),
                "auroc_mean_21b": float(row["auroc_mean"]),
                "auprc_mean_21b": float(row["auprc_mean"]),
                "brier_mean_21b": float(row["brier_mean"]),
                "drug_permutation_delta_21b": float(
                    row["drug_permutation_mean_abs_delta_mean"]
                ),
                "model_file": str(model_path.resolve()),
            }
        )

        print(f"  features:    {len(feature_cols)}")
        print(f"  parameters:  {params}")
        print(f"  saved:       {model_path.resolve()}")

    pd.DataFrame(training_rows).to_csv(
        args.outdir / "finalist_training_summary.csv",
        index=False,
    )

    U.save_json(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "Two finalists for 21D all-drug discrimination; no winner selected.",
            "training_table": str(args.table.resolve()),
            "feature_manifest": str(args.manifest.resolve()),
            "training_rows": int(len(table)),
            "training_patients": int(groups.nunique()),
            "positive_rate": float(y.mean()),
            "finalists": exported,
            "next_stage": "21d_score_all_patient_drug_pairs_two_finalists.py",
        },
        args.outdir / "finalists_manifest.json",
    )

    print("=" * 96)
    print("[OK] BOTH FINALISTS EXPORTED")
    print(f"[OK] {(args.outdir / 'finalists_manifest.json').resolve()}")
    print(f"[OK] {(args.outdir / 'finalist_training_summary.csv').resolve()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
