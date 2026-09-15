#!/usr/bin/env python
"""
24a_build_final_gate_ablation_tables.py

PURPOSE
-------
Build leakage-controlled observed patient–drug training tables for the final
compact-scorer gate ablation.

The four frozen gate conditions are:

1) real_gate
   Final transition-reversal gate (TRG).

2) no_gate
   G = 1 for every patient, drug, and pathway.

3) average_gate
   Patient-independent, drug-specific gate:
       G_avg[d, h] = mean_i G_real[i, d, h]
   The mean is computed across all 987 frozen patients.

4) shuffled_gate
   Patient assignment is disrupted using one fixed permutation:
       G_shuf[i, d, h] = G_real[perm(i), d, h]
   The same patient permutation must later be reused during all-drug scoring.

This script performs feature construction only. It does not train models.

INPUTS
------
data/processed/frozen/pdt_primary_987_with_obsdrug.parquet
data/processed/lincs/lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet

results/gating/drug_aware_utility/21a_observed_pairs/
    feature_manifest.json
    build_metadata.json

OUTPUTS
-------
results/gating/drug_aware_utility/24_final_gate_ablation/24a_tables/
    real_gate_observed_pairs.parquet
    no_gate_observed_pairs.parquet
    average_gate_observed_pairs.parquet
    shuffled_gate_observed_pairs.parquet
    average_gate_by_drug.parquet
    shuffled_patient_mapping.csv
    gate_ablation_manifest.json
    build_summary.csv

All observed-pair tables have the compact-model columns:

    patient_id
    drug
    drug_key
    pcr_binary
    32 x CLIN__*
    50 x THETA__*
    50 x EFFECTIVE_DELTA__*

Total compact features:
    32 + 50 + 50 = 132

FROZEN REAL GATE
----------------
    G = clip(
        1 + gate_alpha * tanh((-Z_theta * Z_delta) / gate_tau),
        gate_min,
        gate_max
    )

    effective_delta = G * delta

The script reuses the exact Hallmark order, clinical schema, standardization
statistics, and TRG parameters frozen by 21A.

IMPORTANT
---------
- No PK__, DRUG__, arm, platform, or observed-treatment metadata is included.
- No outcome labels are used to construct the control gates.
- Existing outputs are protected unless --overwrite is supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_PATIENTS = Path(
    "data/processed/frozen/pdt_primary_987_with_obsdrug.parquet"
)
DEFAULT_LINCS = Path(
    "data/processed/lincs/"
    "lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet"
)
DEFAULT_21A = Path(
    "results/gating/drug_aware_utility/21a_observed_pairs"
)
DEFAULT_OUT = Path(
    "results/gating/drug_aware_utility/"
    "24_final_gate_ablation/24a_tables"
)

EPS = 1e-12
VARIANTS = (
    "real_gate",
    "no_gate",
    "average_gate",
    "shuffled_gate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build observed-pair tables for final gate ablation."
    )
    parser.add_argument("--patients", type=Path, default=DEFAULT_PATIENTS)
    parser.add_argument("--lincs", type=Path, default=DEFAULT_LINCS)
    parser.add_argument(
        "--feature-manifest",
        type=Path,
        default=DEFAULT_21A / "feature_manifest.json",
    )
    parser.add_argument(
        "--build-metadata",
        type=Path,
        default=DEFAULT_21A / "build_metadata.json",
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--shuffle-seed", type=int, default=2401)
    parser.add_argument(
        "--expected-mapped",
        type=int,
        default=624,
        help="Use 0 to disable the mapped-patient count assertion.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(payload, indent=2, default=json_default),
        encoding="utf-8",
    )


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def normalize_name(value: Any) -> str:
    return (
        str(value)
        .strip()
        .upper()
        .replace("-", "_")
        .replace(" ", "_")
    )


def canonical_hallmark(value: Any) -> str:
    name = normalize_name(value)
    prefixes = (
        "THETA_PRIME__",
        "EFFECTIVE_DELTA__",
        "INTERACTION__",
        "DELTA_THETA__",
        "DELTA__",
        "DELTA_",
        "GATE__",
        "THETA__",
        "HALLMARK_",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                changed = True
    return name


def first_existing(
    columns: list[str] | pd.Index,
    candidates: list[str],
) -> str | None:
    lookup = {normalize_name(c): c for c in columns}
    for candidate in candidates:
        hit = lookup.get(normalize_name(candidate))
        if hit is not None:
            return hit
    return None


def identify_lincs_drug_col(df: pd.DataFrame) -> str:
    found = first_existing(
        df.columns,
        [
            "drug",
            "pert_iname",
            "compound",
            "compound_name",
            "drug_name",
        ],
    )
    if found is None:
        raise KeyError("Could not identify the LINCS drug-name column.")
    return found


def ensure_outputs(outdir: Path, overwrite: bool) -> None:
    expected = [
        outdir / f"{variant}_observed_pairs.parquet"
        for variant in VARIANTS
    ] + [
        outdir / "average_gate_by_drug.parquet",
        outdir / "shuffled_patient_mapping.csv",
        outdir / "gate_ablation_manifest.json",
        outdir / "build_summary.csv",
    ]

    existing = [path for path in expected if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "24A outputs already exist:\n"
            + "\n".join(str(path.resolve()) for path in existing)
            + "\nUse --overwrite only when replacement is intentional."
        )
    outdir.mkdir(parents=True, exist_ok=True)


def align_columns(
    patients: pd.DataFrame,
    lincs: pd.DataFrame,
    manifest: dict[str, Any],
    lincs_drug_col: str,
) -> tuple[list[str], list[str], list[str]]:
    hallmark_names = list(manifest["hallmark_names"])

    patient_map = {
        canonical_hallmark(column): column
        for column in patients.columns
    }
    lincs_map = {
        canonical_hallmark(column): column
        for column in lincs.columns
        if column != lincs_drug_col
    }

    missing_patient = [
        hallmark for hallmark in hallmark_names
        if hallmark not in patient_map
    ]
    missing_lincs = [
        hallmark for hallmark in hallmark_names
        if hallmark not in lincs_map
    ]

    if missing_patient or missing_lincs:
        raise RuntimeError(
            "Hallmark alignment failed.\n"
            f"Missing patient Hallmarks: {missing_patient[:10]}\n"
            f"Missing LINCS Hallmarks: {missing_lincs[:10]}"
        )

    return (
        hallmark_names,
        [patient_map[h] for h in hallmark_names],
        [lincs_map[h] for h in hallmark_names],
    )


def build_real_gate(
    z_theta: np.ndarray,
    z_delta: np.ndarray,
    trg: dict[str, Any],
) -> np.ndarray:
    gate = 1.0 + float(trg["gate_alpha"]) * np.tanh(
        (-z_theta * z_delta) / float(trg["gate_tau"])
    )
    return np.clip(
        gate,
        float(trg["gate_min"]),
        float(trg["gate_max"]),
    )


def validate_clean_clinical_schema(
    clinical_columns: list[str],
) -> None:
    forbidden_prefixes = ("PK__", "DRUG__")
    forbidden_exact = {
        "arm",
        "platform_id",
        "characteristics_raw",
        "observed_drug_raw",
        "pcr_binary",
    }

    forbidden = [
        column
        for column in clinical_columns
        if column.startswith(forbidden_prefixes)
        or column in forbidden_exact
    ]

    if forbidden:
        raise RuntimeError(
            "Leakage-sensitive clinical columns detected: "
            + ", ".join(forbidden)
        )

    if len(clinical_columns) != 32:
        raise RuntimeError(
            f"Expected exactly 32 leakage-controlled clinical covariates, "
            f"found {len(clinical_columns)}."
        )


def make_compact_table(
    observed: pd.DataFrame,
    patient_ids: np.ndarray,
    observed_drugs: np.ndarray,
    observed_drug_keys: np.ndarray,
    label_col: str,
    clinical_cols: list[str],
    hallmark_names: list[str],
    theta_observed: np.ndarray,
    effective_delta: np.ndarray,
) -> pd.DataFrame:
    identity = pd.DataFrame(
        {
            "patient_id": patient_ids.astype(str),
            "drug": observed_drugs.astype(str),
            "drug_key": observed_drug_keys.astype(str),
            label_col: observed[label_col].to_numpy(),
        }
    )

    clinical = observed[clinical_cols].reset_index(drop=True).copy()
    clinical.columns = [f"CLIN__{column}" for column in clinical_cols]

    theta = pd.DataFrame(
        theta_observed,
        columns=[f"THETA__{h}" for h in hallmark_names],
    )
    effective = pd.DataFrame(
        effective_delta,
        columns=[f"EFFECTIVE_DELTA__{h}" for h in hallmark_names],
    )

    final = pd.concat(
        [identity, clinical, theta, effective],
        axis=1,
    )

    feature_columns = [
        column
        for column in final.columns
        if column not in {
            "patient_id",
            "drug",
            "drug_key",
            label_col,
        }
    ]

    numeric = final[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise RuntimeError(
            "Missing or nonnumeric compact features: "
            + ", ".join(bad[:15])
        )

    if final.duplicated(["patient_id", "drug_key"]).any():
        raise RuntimeError(
            "Duplicate patient–drug rows detected in compact table."
        )

    return final


def summarize_variant(
    name: str,
    table: pd.DataFrame,
    gate: np.ndarray,
    effective: np.ndarray,
) -> dict[str, Any]:
    return {
        "variant": name,
        "rows": int(len(table)),
        "patients": int(table["patient_id"].nunique()),
        "drugs": int(table["drug_key"].nunique()),
        "features": int(
            table.shape[1] - 4
        ),
        "gate_min": float(np.min(gate)),
        "gate_max": float(np.max(gate)),
        "gate_mean": float(np.mean(gate)),
        "gate_sd": float(np.std(gate, ddof=0)),
        "effective_delta_mean_abs": float(
            np.mean(np.abs(effective))
        ),
        "effective_delta_sd": float(
            np.std(effective, ddof=0)
        ),
    }


def main() -> None:
    args = parse_args()

    for path in [
        args.patients,
        args.lincs,
        args.feature_manifest,
        args.build_metadata,
    ]:
        if not path.exists():
            raise FileNotFoundError(path.resolve())

    ensure_outputs(args.outdir, args.overwrite)

    print("=" * 104)
    print("24A — BUILD FINAL COMPACT-SCORER GATE-ABLATION TABLES")
    print("=" * 104)
    print(f"Patients:          {args.patients.resolve()}")
    print(f"LINCS:             {args.lincs.resolve()}")
    print(f"Feature manifest:  {args.feature_manifest.resolve()}")
    print(f"Build metadata:    {args.build_metadata.resolve()}")
    print(f"Shuffle seed:      {args.shuffle_seed}")
    print(f"Output:            {args.outdir.resolve()}")
    print("-" * 104)

    patients = pd.read_parquet(args.patients).copy()
    lincs = pd.read_parquet(args.lincs).copy()
    manifest = load_json(args.feature_manifest)
    metadata = load_json(args.build_metadata)

    label_col = manifest["label_column"]
    clinical_cols = list(manifest["source_clinical_columns"])
    validate_clean_clinical_schema(clinical_cols)

    lincs_drug_col = identify_lincs_drug_col(lincs)
    hallmark_names, patient_h_cols, lincs_h_cols = align_columns(
        patients=patients,
        lincs=lincs,
        manifest=manifest,
        lincs_drug_col=lincs_drug_col,
    )

    patient_ids = patients.index.astype(str).to_numpy()
    patients["_PATIENT_ID_KEY"] = patient_ids
    patients["_OBS_DRUG_KEY"] = (
        patients["observed_drug_raw"]
        .map(normalize_name)
    )

    lincs["_DRUG_KEY"] = lincs[lincs_drug_col].map(normalize_name)

    if lincs["_DRUG_KEY"].duplicated().any():
        duplicated = (
            lincs.loc[
                lincs["_DRUG_KEY"].duplicated(False),
                "_DRUG_KEY",
            ]
            .drop_duplicates()
            .tolist()
        )
        raise RuntimeError(
            "Duplicate LINCS drug keys detected: "
            + ", ".join(duplicated[:10])
        )

    lincs_lookup = lincs.set_index("_DRUG_KEY", drop=False)
    available_drugs = set(lincs_lookup.index)

    has_observed_drug = (
        patients["observed_drug_raw"].notna()
        & (
            patients["observed_drug_raw"]
            .astype(str)
            .str.strip()
            != ""
        )
    )
    mapped_mask = (
        has_observed_drug
        & patients["_OBS_DRUG_KEY"].isin(available_drugs)
    )

    observed = patients.loc[mapped_mask].copy()
    observed_positions = np.flatnonzero(mapped_mask.to_numpy())

    if args.expected_mapped > 0 and len(observed) != args.expected_mapped:
        raise RuntimeError(
            f"Mapped patients: {len(observed)}; expected "
            f"{args.expected_mapped}."
        )

    if observed[label_col].isna().any():
        raise RuntimeError("Mapped patients contain missing labels.")

    if len(hallmark_names) != 50:
        raise RuntimeError(
            f"Expected 50 Hallmarks, found {len(hallmark_names)}."
        )

    # Frozen original pathway matrices.
    theta_all = patients[patient_h_cols].to_numpy(dtype=float)
    delta_all = lincs[lincs_h_cols].to_numpy(dtype=float)

    if np.isnan(theta_all).any():
        raise RuntimeError("Patient Hallmark matrix contains missing values.")
    if np.isnan(delta_all).any():
        raise RuntimeError("LINCS Hallmark matrix contains missing values.")

    standardization = metadata["standardization"]
    trg = metadata["trg_parameters"]

    theta_mean = np.asarray(
        [
            standardization["theta_mean"][h]
            for h in hallmark_names
        ],
        dtype=float,
    )
    theta_sd = np.asarray(
        [
            standardization["theta_sd"][h]
            for h in hallmark_names
        ],
        dtype=float,
    )
    delta_mean = np.asarray(
        [
            standardization["delta_mean"][h]
            for h in hallmark_names
        ],
        dtype=float,
    )
    delta_sd = np.asarray(
        [
            standardization["delta_sd"][h]
            for h in hallmark_names
        ],
        dtype=float,
    )

    if (np.abs(theta_sd) <= EPS).any():
        raise RuntimeError("Zero patient Hallmark SD detected.")
    if (np.abs(delta_sd) <= EPS).any():
        raise RuntimeError("Zero LINCS Hallmark SD detected.")

    z_theta_all = (theta_all - theta_mean) / theta_sd
    z_delta_all = (delta_all - delta_mean) / delta_sd

    # Fixed patient permutation for shuffled control.
    rng = np.random.default_rng(args.shuffle_seed)
    shuffled_positions = rng.permutation(len(patients))

    shuffle_mapping = pd.DataFrame(
        {
            "target_patient_id": patient_ids,
            "target_position": np.arange(len(patients), dtype=int),
            "donor_patient_id": patient_ids[shuffled_positions],
            "donor_position": shuffled_positions,
        }
    )
    shuffle_mapping.to_csv(
        args.outdir / "shuffled_patient_mapping.csv",
        index=False,
    )

    # Average gate is patient-independent but remains drug/pathway-specific.
    average_gate = np.empty_like(delta_all, dtype=float)

    for drug_idx in range(len(lincs)):
        repeated_delta = np.broadcast_to(
            z_delta_all[drug_idx],
            z_theta_all.shape,
        )
        gate_for_all_patients = build_real_gate(
            z_theta=z_theta_all,
            z_delta=repeated_delta,
            trg=trg,
        )
        average_gate[drug_idx] = gate_for_all_patients.mean(axis=0)

        if (drug_idx + 1) % 256 == 0 or drug_idx + 1 == len(lincs):
            print(
                f"Computed average gates: "
                f"{drug_idx + 1}/{len(lincs)}",
                flush=True,
            )

    average_gate_df = pd.DataFrame(
        average_gate,
        columns=[f"GATE__{h}" for h in hallmark_names],
    )
    average_gate_df.insert(
        0,
        "drug",
        lincs[lincs_drug_col].astype(str).to_numpy(),
    )
    average_gate_df.insert(
        1,
        "drug_key",
        lincs["_DRUG_KEY"].astype(str).to_numpy(),
    )
    average_gate_df.to_parquet(
        args.outdir / "average_gate_by_drug.parquet",
        index=False,
    )

    observed_drug_keys = observed["_OBS_DRUG_KEY"].to_numpy()
    observed_drugs = (
        observed["observed_drug_raw"]
        .astype(str)
        .str.strip()
        .to_numpy()
    )
    observed_patient_ids = observed["_PATIENT_ID_KEY"].to_numpy()

    observed_drug_indices = np.asarray(
        [
            lincs_lookup.index.get_loc(key)
            for key in observed_drug_keys
        ],
        dtype=int,
    )

    theta_observed = theta_all[observed_positions]
    delta_observed = delta_all[observed_drug_indices]
    z_theta_observed = z_theta_all[observed_positions]
    z_delta_observed = z_delta_all[observed_drug_indices]

    real_gate = build_real_gate(
        z_theta=z_theta_observed,
        z_delta=z_delta_observed,
        trg=trg,
    )
    no_gate = np.ones_like(real_gate)
    average_gate_observed = average_gate[observed_drug_indices]

    shuffled_donor_positions = shuffled_positions[observed_positions]
    shuffled_z_theta = z_theta_all[shuffled_donor_positions]
    shuffled_gate = build_real_gate(
        z_theta=shuffled_z_theta,
        z_delta=z_delta_observed,
        trg=trg,
    )

    gates = {
        "real_gate": real_gate,
        "no_gate": no_gate,
        "average_gate": average_gate_observed,
        "shuffled_gate": shuffled_gate,
    }

    summaries: list[dict[str, Any]] = []
    feature_columns: list[str] | None = None

    for variant, gate in gates.items():
        effective = gate * delta_observed

        table = make_compact_table(
            observed=observed,
            patient_ids=observed_patient_ids,
            observed_drugs=observed_drugs,
            observed_drug_keys=observed_drug_keys,
            label_col=label_col,
            clinical_cols=clinical_cols,
            hallmark_names=hallmark_names,
            theta_observed=theta_observed,
            effective_delta=effective,
        )

        path = args.outdir / f"{variant}_observed_pairs.parquet"
        table.to_parquet(path, index=False)

        current_features = [
            column
            for column in table.columns
            if column not in {
                "patient_id",
                "drug",
                "drug_key",
                label_col,
            }
        ]

        if feature_columns is None:
            feature_columns = current_features
        elif current_features != feature_columns:
            raise RuntimeError(
                f"Feature order differs for gate variant {variant}."
            )

        if len(current_features) != 132:
            raise RuntimeError(
                f"{variant}: expected 132 compact features, "
                f"found {len(current_features)}."
            )

        summaries.append(
            summarize_variant(
                name=variant,
                table=table,
                gate=gate,
                effective=effective,
            )
        )
        print(
            f"[OK] {variant}: rows={len(table)}, "
            f"features={len(current_features)}, "
            f"gate=[{gate.min():.4f}, {gate.max():.4f}]"
        )

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(
        args.outdir / "build_summary.csv",
        index=False,
    )

    payload = {
        "schema_version": "24a-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Leakage-controlled final compact-scorer gate ablation."
        ),
        "variants": {
            "real_gate": (
                "Final TRG computed from each patient's own pathway state."
            ),
            "no_gate": "All gate values fixed to 1.",
            "average_gate": (
                "Drug- and pathway-specific gate averaged across all "
                "987 patients; no patient specificity."
            ),
            "shuffled_gate": (
                "Real gate computed after one fixed random reassignment "
                "of patient pathway states."
            ),
        },
        "shuffle_seed": args.shuffle_seed,
        "inputs": {
            "patients": {
                "path": str(args.patients.resolve()),
                "sha256": file_sha256(args.patients),
            },
            "lincs": {
                "path": str(args.lincs.resolve()),
                "sha256": file_sha256(args.lincs),
            },
            "feature_manifest": {
                "path": str(args.feature_manifest.resolve()),
                "sha256": file_sha256(args.feature_manifest),
            },
            "build_metadata": {
                "path": str(args.build_metadata.resolve()),
                "sha256": file_sha256(args.build_metadata),
            },
        },
        "counts": {
            "patients_total": int(len(patients)),
            "patients_mapped": int(len(observed)),
            "lincs_drugs": int(len(lincs)),
            "hallmarks": int(len(hallmark_names)),
            "clinical_features": int(len(clinical_cols)),
            "compact_features": int(len(feature_columns or [])),
        },
        "label_column": label_col,
        "clinical_columns": clinical_cols,
        "hallmark_names": hallmark_names,
        "compact_feature_columns": feature_columns,
        "trg_parameters": trg,
        "standardization": standardization,
        "outputs": {
            variant: str(
                (
                    args.outdir
                    / f"{variant}_observed_pairs.parquet"
                ).resolve()
            )
            for variant in VARIANTS
        },
        "average_gate_file": str(
            (
                args.outdir
                / "average_gate_by_drug.parquet"
            ).resolve()
        ),
        "shuffle_mapping_file": str(
            (
                args.outdir
                / "shuffled_patient_mapping.csv"
            ).resolve()
        ),
    }
    save_json(
        payload,
        args.outdir / "gate_ablation_manifest.json",
    )

    print()
    print("=" * 104)
    print("24A COMPLETE")
    print("=" * 104)
    print(summary_df.to_string(index=False))
    print("-" * 104)
    print(
        f"[OK] "
        f"{(args.outdir / 'gate_ablation_manifest.json').resolve()}"
    )
    print(
        f"[OK] "
        f"{(args.outdir / 'build_summary.csv').resolve()}"
    )
    print("=" * 104)


if __name__ == "__main__":
    main()
