#!/usr/bin/env python
"""
26_final_mechanistic_explainability.py

Exact mechanistic decomposition of the FINAL frozen drug-aware compact PDT.

FINAL MODEL
-----------
32 CLIN + 50 THETA + 50 EFFECTIVE_DELTA = 132 features

The final ProbabilityCalibratedModel contains:
    median imputation
    StandardScaler
    Elastic-Net logistic regression
    1D logistic calibration

For a fixed patient, CLIN and THETA are constant across drugs.
Only EFFECTIVE_DELTA is drug dependent.

The calibrated logit is therefore exactly decomposable as:

    eta_cal = gamma_0 + gamma_1 * eta_base

and each pathway-specific drug contribution is

    contribution_k =
        gamma_1 * beta_k * transformed(EFFECTIVE_DELTA_k)

Outputs are intended for the PDT manuscript, not the older 20e analysis.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(".")

PATIENTS_PATH = Path(
    "data/processed/frozen/"
    "pdt_primary_987_with_obsdrug.parquet"
)

LINCS_PATH = Path(
    "data/processed/lincs/"
    "lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet"
)

MODEL_PATH = Path(
    "results/gating/drug_aware_utility/"
    "24_final_gate_ablation/24b_models/"
    "real_gate_elastic_net.joblib"
)

MODELS_MANIFEST = Path(
    "results/gating/drug_aware_utility/"
    "24_final_gate_ablation/24b_models/"
    "trained_models_manifest.json"
)

BUILD_METADATA = Path(
    "results/gating/drug_aware_utility/"
    "21a_observed_pairs/"
    "build_metadata.json"
)

SCORE_PATH = Path(
    "results/gating/drug_aware_utility/"
    "24_final_gate_ablation/24c_scores/"
    "real_gate_scores.parquet"
)

UTILS_PATH = Path(
    "scripts/gating/drug_aware_utility/21b_utils.py"
)

OUTDIR = Path(
    "results/gating/drug_aware_utility/"
    "26_final_mechanistic_explainability_24b_real"
)

N_SELECTED_PATIENTS = 6
N_TOP_DRUGS = 5
N_BOTTOM_DRUGS = 2
TOP_HALLMARKS_PER_DRUG = 10

EPS = 1e-12


# ======================================================================
# HELPERS
# ======================================================================

def load_21b_utils():
    spec = importlib.util.spec_from_file_location(
        "pdt_21b_utils",
        UTILS_PATH,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not dynamically load {UTILS_PATH}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules["pdt_21b_utils"] = module
    spec.loader.exec_module(module)

    return module


def canonical_hallmark(value):
    x = str(value).strip().upper()

    prefixes = (
        "EFFECTIVE_DELTA__",
        "EFFECTIVE_DELTA_",
        "THETA_PRIME__",
        "THETA_PRIME_",
        "INTERACTION__",
        "INTERACTION_",
        "DELTA_THETA__",
        "DELTA_THETA_",
        "THETA__",
        "THETA_",
        "DELTA__",
        "DELTA_",
        "GATE__",
        "GATE_",
        "HALLMARK_",
    )

    changed = True

    while changed:
        changed = False
        for prefix in prefixes:
            if x.startswith(prefix):
                x = x[len(prefix):]
                changed = True

    return x


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def choose_patients(scores):
    """
    Choose representative patients using final full-library score behavior:
      - highest discrimination
      - lowest discrimination
      - intermediate examples
    """

    summary = (
        scores.groupby("patient_id")["score"]
        .agg(["std", "min", "max"])
        .reset_index()
    )

    summary["range"] = (
        summary["max"] - summary["min"]
    )

    summary = summary.sort_values(
        "std",
        ascending=True,
    ).reset_index(drop=True)

    quantiles = np.linspace(
        0.05,
        0.95,
        N_SELECTED_PATIENTS,
    )

    selected = []

    for q in quantiles:
        idx = int(
            round(
                q * (len(summary) - 1)
            )
        )
        selected.append(
            str(summary.iloc[idx]["patient_id"])
        )

    return list(dict.fromkeys(selected))


# ======================================================================
# MAIN
# ======================================================================

def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 105)
    print(
        "26 â€” FINAL COMPACT PDT "
        "MECHANISTIC EXPLAINABILITY"
    )
    print("=" * 105)

    # ------------------------------------------------------------------
    # Load custom class before loading joblib.
    # ------------------------------------------------------------------

    load_21b_utils()

    model = joblib.load(MODEL_PATH)

    manifest = load_json(
        MODELS_MANIFEST
    )

    build = load_json(
        BUILD_METADATA
    )

    patients = pd.read_parquet(
        PATIENTS_PATH
    ).reset_index(drop=True)

    lincs = pd.read_parquet(
        LINCS_PATH
    ).reset_index(drop=True)

    scores = pd.read_parquet(
        SCORE_PATH
    )

    # ------------------------------------------------------------------
    # Recover final compact feature specification.
    # ------------------------------------------------------------------

    finalist = next(
        item
        for item in manifest["models"]
        if item["variant"]
        == "real_gate"
    )

    feature_cols = list(
        finalist["feature_columns"]
    )

    clin_features = [
        c for c in feature_cols
        if c.startswith("CLIN__")
    ]

    theta_features = [
        c for c in feature_cols
        if c.startswith("THETA__")
    ]

    eff_features = [
        c for c in feature_cols
        if c.startswith(
            "EFFECTIVE_DELTA__"
        )
    ]

    if not (
        len(clin_features) == 32
        and len(theta_features) == 50
        and len(eff_features) == 50
        and len(feature_cols) == 132
    ):
        raise RuntimeError(
            "Unexpected final feature structure: "
            f"CLIN={len(clin_features)}, "
            f"THETA={len(theta_features)}, "
            f"EFFECTIVE={len(eff_features)}, "
            f"TOTAL={len(feature_cols)}"
        )

    print(
        f"Final feature structure: "
        f"{len(clin_features)} + "
        f"{len(theta_features)} + "
        f"{len(eff_features)} = "
        f"{len(feature_cols)}"
    )

    # ------------------------------------------------------------------
    # Recover pipeline internals.
    # ------------------------------------------------------------------

    pipe = model.base_estimator

    imputer = pipe.named_steps["imputer"]
    scaler = pipe.named_steps["scale"]
    logistic = pipe.named_steps["model"]

    calibrator = model.calibrator

    beta = logistic.coef_.reshape(-1)
    intercept = float(
        logistic.intercept_[0]
    )

    if len(beta) != 132:
        raise RuntimeError(
            f"Expected 132 coefficients, "
            f"found {len(beta)}"
        )

    if calibrator is None:
        gamma_0 = 0.0
        gamma_1 = 1.0
    else:
        gamma_0 = float(
            calibrator.intercept_[0]
        )
        gamma_1 = float(
            calibrator.coef_[0, 0]
        )

    print(
        f"Base intercept:       "
        f"{intercept:.8f}"
    )

    print(
        f"Calibration intercept:"
        f" {gamma_0:.8f}"
    )

    print(
        f"Calibration slope:    "
        f"{gamma_1:.8f}"
    )

    # ------------------------------------------------------------------
    # Final non-zero coefficient structure.
    # ------------------------------------------------------------------

    coef_table = pd.DataFrame(
        {
            "feature": feature_cols,
            "coefficient": beta,
        }
    )

    coef_table["block"] = np.where(
        coef_table["feature"].str.startswith(
            "CLIN__"
        ),
        "CLIN",
        np.where(
            coef_table["feature"].str.startswith(
                "THETA__"
            ),
            "THETA",
            "EFFECTIVE_DELTA",
        ),
    )

    coef_table[
        "calibrated_logit_coefficient"
    ] = (
        gamma_1
        * coef_table["coefficient"]
    )

    coef_table[
        "nonzero"
    ] = (
        np.abs(
            coef_table["coefficient"]
        )
        > EPS
    )

    coef_table.to_csv(
        OUTDIR
        / "final_model_coefficients.csv",
        index=False,
    )

    block_summary = (
        coef_table
        .groupby("block")
        .agg(
            n_features=(
                "feature",
                "size",
            ),
            n_nonzero=(
                "nonzero",
                "sum",
            ),
            mean_abs_coefficient=(
                "coefficient",
                lambda s:
                float(
                    np.mean(
                        np.abs(s)
                    )
                ),
            ),
        )
        .reset_index()
    )

    block_summary.to_csv(
        OUTDIR
        / "coefficient_block_summary.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Resolve raw patient and LINCS columns.
    # ------------------------------------------------------------------

    hallmark_names = [
        c.replace(
            "EFFECTIVE_DELTA__",
            "",
        )
        for c in eff_features
    ]

    patient_map = {
        canonical_hallmark(c): c
        for c in patients.columns
    }

    lincs_map = {
        canonical_hallmark(c): c
        for c in lincs.columns
    }

    theta_source_cols = [
        patient_map[h]
        for h in hallmark_names
    ]

    delta_source_cols = [
        lincs_map[h]
        for h in hallmark_names
    ]

    clinical_source_cols = [
        c.replace(
            "CLIN__",
            "",
            1,
        )
        for c in clin_features
    ]

    missing_clin = [
        c
        for c in clinical_source_cols
        if c not in patients.columns
    ]

    if missing_clin:
        raise RuntimeError(
            "Missing clinical source columns: "
            + str(missing_clin)
        )

    # ------------------------------------------------------------------
    # Frozen gate standardization.
    # ------------------------------------------------------------------

    standardization = build[
        "standardization"
    ]

    trg = build[
        "trg_parameters"
    ]

    theta_mean = np.asarray(
        [
            standardization[
                "theta_mean"
            ][h]
            for h in hallmark_names
        ],
        dtype=float,
    )

    theta_sd = np.asarray(
        [
            standardization[
                "theta_sd"
            ][h]
            for h in hallmark_names
        ],
        dtype=float,
    )

    delta_mean = np.asarray(
        [
            standardization[
                "delta_mean"
            ][h]
            for h in hallmark_names
        ],
        dtype=float,
    )

    delta_sd = np.asarray(
        [
            standardization[
                "delta_sd"
            ][h]
            for h in hallmark_names
        ],
        dtype=float,
    )

    delta_matrix = (
        lincs[
            delta_source_cols
        ]
        .to_numpy(dtype=float)
    )

    z_delta = (
        delta_matrix
        - delta_mean
    ) / delta_sd

    drug_col = (
        "drug"
        if "drug" in lincs.columns
        else lincs.columns[0]
    )

    drug_names = (
        lincs[drug_col]
        .astype(str)
        .to_numpy()
    )

    drug_index = {
        str(d): i
        for i, d
        in enumerate(drug_names)
    }

    # ------------------------------------------------------------------
    # Representative patients.
    # ------------------------------------------------------------------

    selected_patients = (
        choose_patients(scores)
    )

    print(
        "Selected patients:",
        selected_patients,
    )

    selected_records = []
    contribution_records = []
    drug_summary_records = []

    max_base_error = 0.0
    max_calibrated_error = 0.0

    # ------------------------------------------------------------------
    # Explain final scores.
    # ------------------------------------------------------------------

    for patient_id in selected_patients:

        patient_idx = int(
            patient_id
        )

        patient = patients.iloc[
            patient_idx
        ]

        patient_scores = (
            scores[
                scores["patient_id"]
                .astype(str)
                == str(patient_id)
            ]
            .sort_values(
                "score",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        top = patient_scores.head(
            N_TOP_DRUGS
        )

        bottom = patient_scores.tail(
            N_BOTTOM_DRUGS
        )

        selected_drugs = pd.concat(
            [top, bottom],
            ignore_index=True,
        )

        theta_vec = (
            patient[
                theta_source_cols
            ]
            .to_numpy(dtype=float)
        )

        z_theta = (
            theta_vec
            - theta_mean
        ) / theta_sd

        clinical_values = (
            patient[
                clinical_source_cols
            ]
            .to_numpy(dtype=float)
        )

        for local_rank, row in (
            selected_drugs
            .reset_index(drop=True)
            .iterrows()
        ):

            drug = str(
                row["drug"]
            )

            if drug not in drug_index:
                raise KeyError(
                    f"Drug absent from LINCS: "
                    f"{drug}"
                )

            didx = drug_index[drug]

            delta = delta_matrix[didx]

            gate = (
                1.0
                + float(
                    trg["gate_alpha"]
                )
                * np.tanh(
                    (
                        -z_theta
                        * z_delta[didx]
                    )
                    / float(
                        trg["gate_tau"]
                    )
                )
            )

            gate = np.clip(
                gate,
                float(trg["gate_min"]),
                float(trg["gate_max"]),
            )

            effective = (
                gate * delta
            )

            X_raw = np.concatenate(
                [
                    clinical_values,
                    theta_vec,
                    effective,
                ]
            ).reshape(1, -1)

            X_df = pd.DataFrame(
                X_raw,
                columns=feature_cols,
            )

            # ----------------------------------------------------------
            # Reproduce final prediction.
            # ----------------------------------------------------------

            model_probability = float(
                model.predict_proba(
                    X_df
                )[0, 1]
            )

            # Exact preprocessing.
            X_imp = imputer.transform(
                X_df
            )

            X_scaled = scaler.transform(
                X_imp
            )

            transformed = (
                X_scaled.reshape(-1)
            )

            base_contributions = (
                beta * transformed
            )

            reconstructed_base_logit = (
                intercept
                + np.sum(
                    base_contributions
                )
            )

            model_base_logit = float(
                logistic.decision_function(
                    X_scaled
                )[0]
            )

            base_error = abs(
                reconstructed_base_logit
                - model_base_logit
            )

            max_base_error = max(
                max_base_error,
                base_error,
            )

            calibrated_logit = (
                gamma_0
                + gamma_1
                * reconstructed_base_logit
            )

            reconstructed_probability = (
                1.0
                / (
                    1.0
                    + np.exp(
                        -calibrated_logit
                    )
                )
            )

            calibrated_error = abs(
                reconstructed_probability
                - model_probability
            )

            max_calibrated_error = max(
                max_calibrated_error,
                calibrated_error,
            )

            # ----------------------------------------------------------
            # Exact drug-dependent contribution block.
            # ----------------------------------------------------------

            eff_start = (
                len(clin_features)
                + len(theta_features)
            )

            eff_transformed = (
                transformed[
                    eff_start:
                    eff_start + 50
                ]
            )

            eff_beta = beta[
                eff_start:
                eff_start + 50
            ]

            base_eff_contrib = (
                eff_beta
                * eff_transformed
            )

            calibrated_eff_contrib = (
                gamma_1
                * base_eff_contrib
            )

            total_drug_contribution = float(
                np.sum(
                    calibrated_eff_contrib
                )
            )

            is_top = (
                local_rank
                < N_TOP_DRUGS
            )

            if is_top:
                rank_label = (
                    local_rank + 1
                )
                selection_type = "top"
            else:
                rank_label = (
                    local_rank
                    - N_TOP_DRUGS
                    + 1
                )
                selection_type = "bottom"

            drug_summary_records.append(
                {
                    "patient_id":
                        patient_id,
                    "selection_type":
                        selection_type,
                    "selection_rank":
                        rank_label,
                    "drug":
                        drug,
                    "reported_score":
                        float(row["score"]),
                    "reconstructed_probability":
                        reconstructed_probability,
                    "base_logit":
                        reconstructed_base_logit,
                    "calibrated_logit":
                        calibrated_logit,
                    "drug_specific_calibrated_logit_contribution":
                        total_drug_contribution,
                    "mean_abs_effective_delta":
                        float(
                            np.mean(
                                np.abs(
                                    effective
                                )
                            )
                        ),
                    "max_abs_effective_delta":
                        float(
                            np.max(
                                np.abs(
                                    effective
                                )
                            )
                        ),
                }
            )

            for k, hallmark in enumerate(
                hallmark_names
            ):

                contribution_records.append(
                    {
                        "patient_id":
                            patient_id,
                        "selection_type":
                            selection_type,
                        "selection_rank":
                            rank_label,
                        "drug":
                            drug,
                        "hallmark":
                            hallmark,
                        "baseline_theta":
                            theta_vec[k],
                        "lincs_delta":
                            delta[k],
                        "gate":
                            gate[k],
                        "effective_delta":
                            effective[k],
                        "model_coefficient":
                            eff_beta[k],
                        "transformed_effective_delta":
                            eff_transformed[k],
                        "base_logit_contribution":
                            base_eff_contrib[k],
                        "calibrated_logit_contribution":
                            calibrated_eff_contrib[k],
                    }
                )

        selected_records.append(
            {
                "patient_id":
                    patient_id,
                "score_sd":
                    float(
                        patient_scores[
                            "score"
                        ].std(ddof=0)
                    ),
                "score_range":
                    float(
                        patient_scores[
                            "score"
                        ].max()
                        -
                        patient_scores[
                            "score"
                        ].min()
                    ),
                "top_drug":
                    str(
                        patient_scores.iloc[
                            0
                        ]["drug"]
                    ),
                "top_score":
                    float(
                        patient_scores.iloc[
                            0
                        ]["score"]
                    ),
            }
        )

    # ------------------------------------------------------------------
    # Save detailed outputs.
    # ------------------------------------------------------------------

    selected_df = pd.DataFrame(
        selected_records
    )

    drug_df = pd.DataFrame(
        drug_summary_records
    )

    contrib_df = pd.DataFrame(
        contribution_records
    )

    selected_df.to_csv(
        OUTDIR
        / "selected_patients.csv",
        index=False,
    )

    drug_df.to_csv(
        OUTDIR
        / "selected_patient_drug_summary.csv",
        index=False,
    )

    contrib_df.to_csv(
        OUTDIR
        / "hallmark_contribution_decomposition.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Cohort/selected-example Hallmark summary.
    # ------------------------------------------------------------------

    pathway_summary = (
        contrib_df
        .groupby("hallmark")
        .agg(
            mean_contribution=(
                "calibrated_logit_contribution",
                "mean",
            ),
            mean_abs_contribution=(
                "calibrated_logit_contribution",
                lambda s:
                float(
                    np.mean(
                        np.abs(s)
                    )
                ),
            ),
            median_abs_contribution=(
                "calibrated_logit_contribution",
                lambda s:
                float(
                    np.median(
                        np.abs(s)
                    )
                ),
            ),
            nonzero_fraction=(
                "model_coefficient",
                lambda s:
                float(
                    np.mean(
                        np.abs(s)
                        > EPS
                    )
                ),
            ),
        )
        .sort_values(
            "mean_abs_contribution",
            ascending=False,
        )
        .reset_index()
    )

    pathway_summary.to_csv(
        OUTDIR
        / "pathway_contribution_summary.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Publication-ready top pathways for each explained drug.
    # ------------------------------------------------------------------

    top_rows = []

    for (
        patient_id,
        selection_type,
        selection_rank,
        drug,
    ), group in contrib_df.groupby(
        [
            "patient_id",
            "selection_type",
            "selection_rank",
            "drug",
        ]
    ):

        g = group.copy()

        g["abs_contribution"] = np.abs(
            g[
                "calibrated_logit_contribution"
            ]
        )

        g = g.sort_values(
            "abs_contribution",
            ascending=False,
        ).head(
            TOP_HALLMARKS_PER_DRUG
        )

        top_rows.append(g)

    publication_df = pd.concat(
        top_rows,
        ignore_index=True,
    )

    publication_df.to_csv(
        OUTDIR
        / "publication_top_hallmark_contributions.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Validation summary.
    # ------------------------------------------------------------------

    summary = {
        "model":
            str(MODEL_PATH.resolve()),
        "configuration":
            "drug_aware_compact",
        "features_total":
            len(feature_cols),
        "clinical_features":
            len(clin_features),
        "theta_features":
            len(theta_features),
        "effective_delta_features":
            len(eff_features),
        "base_model_intercept":
            intercept,
        "calibration_intercept":
            gamma_0,
        "calibration_slope":
            gamma_1,
        "max_base_logit_reconstruction_error":
            max_base_error,
        "max_final_probability_reconstruction_error":
            max_calibrated_error,
        "selected_patients":
            selected_patients,
        "selected_patient_count":
            len(selected_patients),
        "top_drugs_per_patient":
            N_TOP_DRUGS,
        "bottom_drugs_per_patient":
            N_BOTTOM_DRUGS,
    }

    with open(
        OUTDIR
        / "mechanistic_validation_summary.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
        )

    # ------------------------------------------------------------------
    # Console summary.
    # ------------------------------------------------------------------

    print()
    print("=" * 105)
    print(
        "EXACT DECOMPOSITION VALIDATION"
    )
    print("=" * 105)

    print(
        "Maximum base-logit "
        "reconstruction error:     "
        f"{max_base_error:.3e}"
    )

    print(
        "Maximum calibrated "
        "probability error:        "
        f"{max_calibrated_error:.3e}"
    )

    print()
    print(
        "Non-zero coefficients by block:"
    )
    print(
        block_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "Top intervention Hallmarks "
        "by mean absolute calibrated-"
        "logit contribution:"
    )

    print(
        pathway_summary.head(
            15
        ).to_string(
            index=False
        )
    )

    print("-" * 105)

    print(
        "[OK]",
        (
            OUTDIR
            / "mechanistic_validation_summary.json"
        ).resolve(),
    )

    print(
        "[OK]",
        (
            OUTDIR
            / "final_model_coefficients.csv"
        ).resolve(),
    )

    print(
        "[OK]",
        (
            OUTDIR
            / "hallmark_contribution_decomposition.csv"
        ).resolve(),
    )

    print(
        "[OK]",
        (
            OUTDIR
            / "pathway_contribution_summary.csv"
        ).resolve(),
    )

    print(
        "[OK]",
        (
            OUTDIR
            / "publication_top_hallmark_contributions.csv"
        ).resolve(),
    )

    print("=" * 105)


if __name__ == "__main__":
    main()