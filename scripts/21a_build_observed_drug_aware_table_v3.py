#!/usr/bin/env python
"""
21a_build_observed_drug_aware_table_v3.py

PURPOSE
-------
Build the single frozen observed patient–drug training table for the
drug-aware PDT utility layer.

This script performs feature construction only. It does not train models.

DEFAULT INPUTS
--------------
1) data/processed/frozen/pdt_primary_987_with_obsdrug.parquet
2) data/processed/lincs/
   lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet

OPTIONAL INPUT
--------------
A frozen outcome-model joblib bundle containing:
    hallmark_cols
    clinical_cols
    feature_cols

OUTPUTS
-------
results/gating/drug_aware_utility/21a_observed_pairs/
    observed_drug_aware_pairs.parquet
    observed_drug_aware_pairs.csv
    feature_manifest.json
    build_metadata.json
    mapping_summary.csv
    unmapped_patients.csv

FROZEN TRG
----------
gate_alpha = 0.75
gate_tau   = 0.75
gate_min   = 0.25
gate_max   = 1.75
transition_alpha = 1.0

Gate:
    G = clip(
        1 + gate_alpha * tanh((-Z_theta * Z_delta) / gate_tau),
        gate_min,
        gate_max
    )

Transition:
    effective_delta = G * delta
    theta_prime = theta + transition_alpha * effective_delta

NOTES
-----
- Patient Hallmarks are standardized pathway-wise across patients.
- Drug perturbations are standardized pathway-wise across drugs.
- The original unstandardized Hallmark values are retained in feature blocks.
- Existing outputs are protected unless --overwrite is supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd


DEFAULT_PATIENTS = Path(
    "data/processed/frozen/pdt_primary_987_with_obsdrug.parquet"
)
DEFAULT_LINCS = Path(
    "data/processed/lincs/"
    "lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet"
)
DEFAULT_OUTDIR = Path(
    "results/gating/drug_aware_utility/21a_observed_pairs"
)

GATE_ALPHA = 0.75
GATE_TAU = 0.75
GATE_MIN = 0.25
GATE_MAX = 1.75
TRANSITION_ALPHA = 1.0
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the frozen observed drug-aware PDT table."
    )
    parser.add_argument("--patients", type=Path, default=DEFAULT_PATIENTS)
    parser.add_argument("--lincs", type=Path, default=DEFAULT_LINCS)
    parser.add_argument(
        "--model-bundle",
        type=Path,
        default=None,
        help=(
            "Optional joblib bundle containing hallmark_cols and clinical_cols. "
            "When omitted, the script searches common model directories and "
            "then falls back to safe column inference."
        ),
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--patient-id-col",
        type=str,
        default=None,
        help="Override the patient identifier column.",
    )
    parser.add_argument(
        "--drug-col",
        type=str,
        default=None,
        help="Override the observed-drug column.",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default="pcr_binary",
        help="Outcome label column.",
    )
    parser.add_argument(
        "--expected-mapped",
        type=int,
        default=624,
        help="Expected mapped patient count. Use 0 to disable the check.",
    )
    parser.add_argument(
        "--write-csv",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_name(value: Any) -> str:
    return str(value).strip().upper().replace("-", "_").replace(" ", "_")


def canonical_hallmark(value: Any) -> str:
    """Return a common Hallmark key across patient and LINCS schemas.

    The frozen patient table uses ``HALLMARK_*`` columns, while LINCS files
    may use forms such as ``DELTA__HALLMARK_*``, ``DELTA_HALLMARK_*`` or
    ``delta_theta_HALLMARK_*``.  Taking everything after the last
    ``HALLMARK_`` token makes the alignment independent of those prefixes.
    """
    name = normalize_name(value)

    hallmark_token = "HALLMARK_"
    if hallmark_token in name:
        return name.rsplit(hallmark_token, 1)[1]

    # Fallback for already canonical LINCS columns such as ``APOPTOSIS`` or
    # for feature-block prefixes without the literal HALLMARK token.
    prefixes = (
        "THETA_PRIME__",
        "THETA_PRIME_",
        "EFFECTIVE_DELTA__",
        "EFFECTIVE_DELTA_",
        "DELTA_THETA__",
        "DELTA_THETA_",
        "DELTA__",
        "DELTA_",
        "GATE__",
        "GATE_",
        "THETA__",
        "THETA_",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                changed = True
                break
    return name


def first_existing(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    lookup = {normalize_name(c): c for c in columns}
    for candidate in candidates:
        hit = lookup.get(normalize_name(candidate))
        if hit is not None:
            return hit
    return None


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Not JSON serializable: {type(value)!r}")


def find_model_bundle(explicit: Path | None) -> tuple[Path | None, dict[str, Any] | None]:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(
                f"Specified model bundle does not exist: {explicit.resolve()}"
            )
        obj = joblib.load(explicit)
        if not isinstance(obj, dict):
            raise TypeError("Model bundle must be a dictionary.")
        return explicit, obj

    search_roots = [
        Path("results/gating"),
        Path("data/processed"),
        Path("models"),
    ]
    candidates: list[Path] = []
    for root in search_roots:
        if root.exists():
            candidates.extend(root.rglob("*.joblib"))

    for path in sorted(candidates):
        try:
            obj = joblib.load(path)
        except Exception:
            continue
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("hallmark_cols"), (list, tuple))
            and isinstance(obj.get("clinical_cols"), (list, tuple))
        ):
            return path, obj

    return None, None


def infer_patient_id_col(df: pd.DataFrame, override: str | None) -> str:
    if override:
        if override not in df.columns:
            raise KeyError(f"Patient ID column not found: {override}")
        return override

    found = first_existing(
        df.columns,
        [
            "patient_id",
            "Patient_ID",
            "sample_id",
            "participant_id",
            "research_id",
            "id",
        ],
    )
    if found is not None:
        return found

    # This PDT cohort stores patient identity in the parquet index rather
    # than in a named column. Materialize that index deterministically.
    generated = "__PATIENT_ID_FROM_INDEX__"
    if generated in df.columns:
        return generated
    df[generated] = df.index.astype(str)
    return generated


def infer_drug_col(df: pd.DataFrame, override: str | None) -> str:
    if override:
        if override not in df.columns:
            raise KeyError(f"Observed-drug column not found: {override}")
        return override

    found = first_existing(
        df.columns,
        [
            "observed_drug",
            "observed_drug_raw",
            "obs_drug",
            "mapped_observed_drug",
            "lincs_observed_drug",
            "drug",
            "treatment_drug",
        ],
    )
    if found is None:
        raise KeyError(
            "Could not identify the observed-drug column. "
            "Pass --drug-col explicitly."
        )
    return found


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


def resolve_hallmark_columns(
    patients: pd.DataFrame,
    lincs: pd.DataFrame,
    bundle: dict[str, Any] | None,
    lincs_drug_col: str,
) -> tuple[list[str], list[str], list[str]]:
    """
    Returns:
        canonical hallmark names,
        patient hallmark columns in canonical order,
        LINCS hallmark columns in canonical order
    """
    if bundle is not None:
        requested = [canonical_hallmark(c) for c in bundle["hallmark_cols"]]
    else:
        patient_map = {
            canonical_hallmark(c): c
            for c in patients.columns
            if normalize_name(c).startswith("HALLMARK_")
        }
        lincs_map = {
            canonical_hallmark(c): c
            for c in lincs.columns
            if c != lincs_drug_col
        }
        requested = sorted(set(patient_map).intersection(lincs_map))

    patient_map = {canonical_hallmark(c): c for c in patients.columns}
    lincs_map = {
        canonical_hallmark(c): c
        for c in lincs.columns
        if c != lincs_drug_col
    }

    missing_patient = [h for h in requested if h not in patient_map]
    missing_lincs = [h for h in requested if h not in lincs_map]
    if missing_patient or missing_lincs:
        raise RuntimeError(
            "Hallmark alignment failed.\n"
            f"Missing in patient table: {missing_patient[:10]}\n"
            f"Missing in LINCS table: {missing_lincs[:10]}"
        )

    if len(requested) != 50:
        raise RuntimeError(
            f"Expected 50 aligned Hallmarks, found {len(requested)}."
        )

    return (
        requested,
        [patient_map[h] for h in requested],
        [lincs_map[h] for h in requested],
    )


def resolve_clinical_columns(
    patients: pd.DataFrame,
    bundle: dict[str, Any] | None,
    excluded: set[str],
) -> list[str]:
    if bundle is not None:
        cols = [c for c in bundle["clinical_cols"] if c in patients.columns]
        missing = [c for c in bundle["clinical_cols"] if c not in patients.columns]
        if missing:
            raise RuntimeError(
                "Clinical columns from model bundle are missing in patient table: "
                + ", ".join(missing)
            )
        return cols

    # Conservative fallback: only numeric/bool columns, excluding IDs,
    # labels, Hallmarks, treatment metadata and obvious bookkeeping.
    cols: list[str] = []
    forbidden_tokens = (
        "patient",
        "sample",
        "drug",
        "arm",
        "treatment",
        "pcr",
        "response",
        "label",
        "fold",
        "split",
        "index",
    )
    for col in patients.columns:
        if col in excluded:
            continue
        normalized = normalize_name(col)
        if normalized.startswith("HALLMARK_"):
            continue
        if any(token.upper() in normalized for token in forbidden_tokens):
            continue
        if (
            pd.api.types.is_numeric_dtype(patients[col])
            or pd.api.types.is_bool_dtype(patients[col])
        ):
            cols.append(col)

    if not cols:
        raise RuntimeError(
            "No clinical columns could be inferred. Supply --model-bundle."
        )
    return cols


def zscore_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    numeric = frame.astype(np.float64)
    mean = numeric.mean(axis=0)
    sd = numeric.std(axis=0, ddof=0)
    zero_sd = sd.abs() <= EPS
    if zero_sd.any():
        names = list(sd.index[zero_sd])
        raise RuntimeError(
            "Cannot standardize constant Hallmark columns: "
            + ", ".join(names[:10])
        )
    z = (numeric - mean) / sd
    return z, mean, sd


def ensure_outputs_available(paths: list[Path], overwrite: bool) -> None:
    existing = [p for p in paths if p.exists()]
    if existing and not overwrite:
        rendered = "\n".join(str(p.resolve()) for p in existing)
        raise FileExistsError(
            "One or more outputs already exist:\n"
            f"{rendered}\n"
            "Use --overwrite only when replacement is intentional."
        )


def main() -> None:
    args = parse_args()

    if not args.patients.exists():
        raise FileNotFoundError(
            f"Patient table not found: {args.patients.resolve()}"
        )
    if not args.lincs.exists():
        raise FileNotFoundError(
            f"LINCS table not found: {args.lincs.resolve()}"
        )

    args.outdir.mkdir(parents=True, exist_ok=True)

    parquet_out = args.outdir / "observed_drug_aware_pairs.parquet"
    csv_out = args.outdir / "observed_drug_aware_pairs.csv"
    manifest_out = args.outdir / "feature_manifest.json"
    metadata_out = args.outdir / "build_metadata.json"
    mapping_out = args.outdir / "mapping_summary.csv"
    unmapped_out = args.outdir / "unmapped_patients.csv"

    output_paths = [
        parquet_out,
        manifest_out,
        metadata_out,
        mapping_out,
        unmapped_out,
    ]
    if args.write_csv:
        output_paths.append(csv_out)
    ensure_outputs_available(output_paths, args.overwrite)

    print("=" * 88)
    print("21A — BUILD OBSERVED DRUG-AWARE PDT TABLE")
    print("=" * 88)
    print(f"Patients: {args.patients.resolve()}")
    print(f"LINCS:    {args.lincs.resolve()}")

    patients = pd.read_parquet(args.patients)
    lincs = pd.read_parquet(args.lincs)

    patient_id_col = infer_patient_id_col(patients, args.patient_id_col)
    drug_col = infer_drug_col(patients, args.drug_col)
    if args.label_col not in patients.columns:
        raise KeyError(f"Label column not found: {args.label_col}")
    lincs_drug_col = identify_lincs_drug_col(lincs)

    bundle_path, bundle = find_model_bundle(args.model_bundle)
    if bundle_path is not None:
        print(f"Feature bundle: {bundle_path.resolve()}")
    else:
        print(
            "Feature bundle: not found; using conservative column inference."
        )

    hallmark_names, patient_h_cols, lincs_h_cols = resolve_hallmark_columns(
        patients=patients,
        lincs=lincs,
        bundle=bundle,
        lincs_drug_col=lincs_drug_col,
    )

    excluded = {
        patient_id_col,
        drug_col,
        args.label_col,
        *patient_h_cols,
    }
    clinical_cols = resolve_clinical_columns(
        patients=patients,
        bundle=bundle,
        excluded=excluded,
    )

    # Normalize identifiers and drug names.
    patients = patients.copy()
    lincs = lincs.copy()
    patients["_PATIENT_ID_KEY"] = patients[patient_id_col].astype(str).str.strip()
    patients["_OBS_DRUG_KEY"] = patients[drug_col].map(normalize_name)
    lincs["_DRUG_KEY"] = lincs[lincs_drug_col].map(normalize_name)

    if patients["_PATIENT_ID_KEY"].duplicated().any():
        dup = patients.loc[
            patients["_PATIENT_ID_KEY"].duplicated(False),
            "_PATIENT_ID_KEY",
        ].head(10)
        raise RuntimeError(
            "Duplicate patient IDs detected: " + ", ".join(dup.astype(str))
        )

    if lincs["_DRUG_KEY"].duplicated().any():
        duplicated_drugs = (
            lincs.loc[lincs["_DRUG_KEY"].duplicated(False), "_DRUG_KEY"]
            .drop_duplicates()
            .tolist()
        )
        raise RuntimeError(
            "LINCS table contains duplicated drug rows. Aggregate them before "
            "running 21A. Examples: "
            + ", ".join(duplicated_drugs[:10])
        )

    lincs_lookup = lincs.set_index("_DRUG_KEY", drop=False)
    available_drugs = set(lincs_lookup.index)

    has_drug = patients[drug_col].notna() & (
        patients[drug_col].astype(str).str.strip() != ""
    )
    mapped_mask = has_drug & patients["_OBS_DRUG_KEY"].isin(available_drugs)

    unmapped = patients.loc[
        ~mapped_mask,
        [patient_id_col, drug_col, args.label_col],
    ].copy()
    unmapped["reason"] = np.where(
        ~has_drug.loc[~mapped_mask],
        "missing_observed_drug",
        "observed_drug_not_in_lincs",
    )
    unmapped.to_csv(unmapped_out, index=False)

    observed = patients.loc[mapped_mask].copy()
    if observed.empty:
        raise RuntimeError("No observed patient–drug rows were mapped.")

    if args.expected_mapped > 0 and len(observed) != args.expected_mapped:
        raise RuntimeError(
            f"Mapped patient count is {len(observed)}, "
            f"expected {args.expected_mapped}. "
            "Inspect unmapped_patients.csv or use --expected-mapped 0 "
            "only after confirming the cohort intentionally changed."
        )

    if observed[args.label_col].isna().any():
        raise RuntimeError("Mapped patients contain missing outcome labels.")

    # Original patient and drug matrices in common canonical Hallmark order.
    theta = observed[patient_h_cols].astype(np.float64).copy()
    theta.columns = hallmark_names

    delta = (
        lincs_lookup.loc[observed["_OBS_DRUG_KEY"], lincs_h_cols]
        .reset_index(drop=True)
        .astype(np.float64)
    )
    delta.columns = hallmark_names
    delta.index = observed.index

    if theta.isna().any().any():
        raise RuntimeError("Missing patient Hallmark values detected.")
    if delta.isna().any().any():
        raise RuntimeError("Missing LINCS perturbation values detected.")

    # Standardization statistics are computed from the full frozen patient
    # cohort and full LINCS library, not only the 624 mapped rows.
    theta_all = patients[patient_h_cols].astype(np.float64).copy()
    theta_all.columns = hallmark_names
    _, theta_mean, theta_sd = zscore_frame(theta_all)

    delta_all = lincs[lincs_h_cols].astype(np.float64).copy()
    delta_all.columns = hallmark_names
    _, delta_mean, delta_sd = zscore_frame(delta_all)

    z_theta = (theta - theta_mean) / theta_sd
    z_delta = (delta - delta_mean) / delta_sd

    gate = 1.0 + GATE_ALPHA * np.tanh(
        (-z_theta.to_numpy() * z_delta.to_numpy()) / GATE_TAU
    )
    gate = np.clip(gate, GATE_MIN, GATE_MAX)
    gate = pd.DataFrame(gate, index=observed.index, columns=hallmark_names)

    effective_delta = gate * delta
    theta_prime = theta + TRANSITION_ALPHA * effective_delta
    interaction = theta * effective_delta

    # Prefix every feature block explicitly.
    theta_out = theta.add_prefix("THETA__")
    clin_out = observed[clinical_cols].copy()
    clin_out.columns = [f"CLIN__{c}" for c in clinical_cols]
    delta_out = delta.add_prefix("DELTA__")
    gate_out = gate.add_prefix("GATE__")
    eff_out = effective_delta.add_prefix("EFFECTIVE_DELTA__")
    theta_prime_out = theta_prime.add_prefix("THETA_PRIME__")
    interaction_out = interaction.add_prefix("INTERACTION__")

    identity = pd.DataFrame(
        {
            "patient_id": observed["_PATIENT_ID_KEY"].values,
            "drug": observed[drug_col].astype(str).str.strip().values,
            "drug_key": observed["_OBS_DRUG_KEY"].values,
            args.label_col: observed[args.label_col].values,
        },
        index=observed.index,
    )

    final = pd.concat(
        [
            identity,
            theta_out,
            clin_out,
            delta_out,
            gate_out,
            eff_out,
            theta_prime_out,
            interaction_out,
        ],
        axis=1,
    ).reset_index(drop=True)

    if final.duplicated(["patient_id", "drug_key"]).any():
        raise RuntimeError("Duplicate patient–drug rows exist in final table.")

    feature_cols = [
        c
        for c in final.columns
        if c not in {"patient_id", "drug", "drug_key", args.label_col}
    ]
    numeric_features = final[feature_cols].apply(pd.to_numeric, errors="coerce")
    if numeric_features.isna().any().any():
        bad = numeric_features.columns[numeric_features.isna().any()].tolist()
        raise RuntimeError(
            "Missing/non-numeric values detected in generated features: "
            + ", ".join(bad[:15])
        )

    gate_min_actual = float(gate.min().min())
    gate_max_actual = float(gate.max().max())
    if gate_min_actual < GATE_MIN - 1e-10:
        raise RuntimeError("Computed gate falls below the frozen minimum.")
    if gate_max_actual > GATE_MAX + 1e-10:
        raise RuntimeError("Computed gate exceeds the frozen maximum.")

    final.to_parquet(parquet_out, index=False)
    if args.write_csv:
        final.to_csv(csv_out, index=False)

    mapping_summary = (
        observed.groupby([drug_col, "_OBS_DRUG_KEY"], dropna=False)
        .agg(
            n_patients=(patient_id_col, "size"),
            n_responders=(args.label_col, "sum"),
            response_rate=(args.label_col, "mean"),
        )
        .reset_index()
        .rename(
            columns={
                drug_col: "observed_drug",
                "_OBS_DRUG_KEY": "drug_key",
            }
        )
        .sort_values(["n_patients", "observed_drug"], ascending=[False, True])
    )
    mapping_summary.to_csv(mapping_out, index=False)

    blocks = {
        "theta": list(theta_out.columns),
        "clinical": list(clin_out.columns),
        "delta": list(delta_out.columns),
        "gate": list(gate_out.columns),
        "effective_delta": list(eff_out.columns),
        "theta_prime": list(theta_prime_out.columns),
        "interaction": list(interaction_out.columns),
    }

    feature_configurations = {
        "baseline_theta_prime": (
            blocks["clinical"] + blocks["theta_prime"]
        ),
        "drug_aware_compact": (
            blocks["clinical"]
            + blocks["theta"]
            + blocks["effective_delta"]
        ),
        "drug_aware_interaction": (
            blocks["clinical"]
            + blocks["theta"]
            + blocks["effective_delta"]
            + blocks["interaction"]
        ),
        "full_mechanistic": (
            blocks["clinical"]
            + blocks["theta"]
            + blocks["delta"]
            + blocks["gate"]
            + blocks["effective_delta"]
        ),
    }

    manifest = {
        "schema_version": "21a-v1",
        "identity_columns": [
            "patient_id",
            "drug",
            "drug_key",
            args.label_col,
        ],
        "label_column": args.label_col,
        "hallmark_names": hallmark_names,
        "source_patient_hallmark_columns": patient_h_cols,
        "source_lincs_hallmark_columns": lincs_h_cols,
        "source_clinical_columns": clinical_cols,
        "feature_blocks": blocks,
        "feature_configurations": feature_configurations,
        "all_feature_columns": feature_cols,
        "all_output_columns": list(final.columns),
        "counts": {
            "patients_total": int(len(patients)),
            "patients_with_observed_drug": int(has_drug.sum()),
            "patients_mapped": int(len(observed)),
            "patients_unmapped": int(len(unmapped)),
            "lincs_drugs": int(len(lincs)),
            "hallmarks": int(len(hallmark_names)),
            "clinical_features": int(len(clinical_cols)),
            "total_generated_features": int(len(feature_cols)),
        },
    }
    manifest_out.write_text(
        json.dumps(manifest, indent=2, default=json_ready),
        encoding="utf-8",
    )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "python": sys.version,
        "platform": platform.platform(),
        "inputs": {
            "patients": {
                "path": str(args.patients.resolve()),
                "sha256": file_sha256(args.patients),
                "shape": list(patients.shape),
            },
            "lincs": {
                "path": str(args.lincs.resolve()),
                "sha256": file_sha256(args.lincs),
                "shape": list(lincs.shape),
            },
            "model_bundle": (
                {
                    "path": str(bundle_path.resolve()),
                    "sha256": file_sha256(bundle_path),
                }
                if bundle_path is not None
                else None
            ),
        },
        "source_columns": {
            "patient_id": patient_id_col,
            "observed_drug": drug_col,
            "lincs_drug": lincs_drug_col,
            "label": args.label_col,
        },
        "trg_parameters": {
            "gate_alpha": GATE_ALPHA,
            "gate_tau": GATE_TAU,
            "gate_min": GATE_MIN,
            "gate_max": GATE_MAX,
            "transition_alpha": TRANSITION_ALPHA,
        },
        "standardization": {
            "patient_theta_reference": "all frozen patients",
            "lincs_delta_reference": "all LINCS drugs",
            "ddof": 0,
            "theta_mean": theta_mean.to_dict(),
            "theta_sd": theta_sd.to_dict(),
            "delta_mean": delta_mean.to_dict(),
            "delta_sd": delta_sd.to_dict(),
        },
        "validation": {
            "expected_mapped": args.expected_mapped,
            "mapped_actual": int(len(observed)),
            "duplicates": 0,
            "missing_generated_features": 0,
            "gate_min_actual": gate_min_actual,
            "gate_max_actual": gate_max_actual,
        },
        "outputs": {
            "parquet": str(parquet_out.resolve()),
            "csv": str(csv_out.resolve()) if args.write_csv else None,
            "feature_manifest": str(manifest_out.resolve()),
            "mapping_summary": str(mapping_out.resolve()),
            "unmapped_patients": str(unmapped_out.resolve()),
        },
    }
    metadata_out.write_text(
        json.dumps(metadata, indent=2, default=json_ready),
        encoding="utf-8",
    )

    print("-" * 88)
    print("VALIDATION SUMMARY")
    print("-" * 88)
    print(f"Patients total:             {len(patients)}")
    print(f"Patients mapped:            {len(observed)}")
    print(f"Patients unmapped:          {len(unmapped)}")
    print(f"LINCS drugs:                {len(lincs)}")
    print(f"Hallmarks:                  {len(hallmark_names)}")
    print(f"Clinical features:          {len(clinical_cols)}")
    print(f"THETA features:             {len(blocks['theta'])}")
    print(f"DELTA features:             {len(blocks['delta'])}")
    print(f"GATE features:              {len(blocks['gate'])}")
    print(f"EFFECTIVE_DELTA features:   {len(blocks['effective_delta'])}")
    print(f"THETA_PRIME features:       {len(blocks['theta_prime'])}")
    print(f"INTERACTION features:       {len(blocks['interaction'])}")
    print(f"Total generated features:   {len(feature_cols)}")
    print(f"Gate observed range:        [{gate_min_actual:.6f}, {gate_max_actual:.6f}]")
    print("-" * 88)
    print(f"[OK] {parquet_out.resolve()}")
    if args.write_csv:
        print(f"[OK] {csv_out.resolve()}")
    print(f"[OK] {manifest_out.resolve()}")
    print(f"[OK] {metadata_out.resolve()}")
    print(f"[OK] {mapping_out.resolve()}")
    print(f"[OK] {unmapped_out.resolve()}")
    print("=" * 88)


if __name__ == "__main__":
    main()
