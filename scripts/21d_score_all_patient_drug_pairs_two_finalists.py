#!/usr/bin/env python
"""
21d_score_all_patient_drug_pairs_two_finalists.py

Score every frozen patient against every LINCS drug using BOTH 21C finalists:
  1) baseline_theta_prime + Elastic Net
  2) drug_aware_compact + Elastic Net

The frozen smooth TRG is reconstructed from 21A build_metadata.json.
The script also computes the within-patient discrimination metrics that
previously exposed the failed near-flat ranking model.

Outputs:
results/gating/drug_aware_utility/21d_all_drug_scores/
    baseline_theta_prime_scores.parquet
    drug_aware_compact_scores.parquet
    combined_scores.parquet
    per_patient_discrimination.csv
    score_discrimination_summary.csv
    selected_patient_extremes.csv
    run_metadata.json
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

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
DEFAULT_21A = Path("results/gating/drug_aware_utility/21a_observed_pairs")
DEFAULT_21C = Path("results/gating/drug_aware_utility/21c_two_finalists")
DEFAULT_OUT = Path("results/gating/drug_aware_utility/21d_all_drug_scores")


def load_utils():
    path = Path(__file__).with_name("21b_utils.py")
    if not path.exists():
        raise FileNotFoundError(
            f"Required utility module must be beside 21D: {path}"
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
    p.add_argument("--patients", type=Path, default=DEFAULT_PATIENTS)
    p.add_argument("--lincs", type=Path, default=DEFAULT_LINCS)
    p.add_argument(
        "--feature-manifest",
        type=Path,
        default=DEFAULT_21A / "feature_manifest.json",
    )
    p.add_argument(
        "--build-metadata",
        type=Path,
        default=DEFAULT_21A / "build_metadata.json",
    )
    p.add_argument(
        "--finalists-manifest",
        type=Path,
        default=DEFAULT_21C / "finalists_manifest.json",
    )
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--patient-batch-size", type=int, default=20)
    p.add_argument("--extreme-patients", type=int, default=10)
    p.add_argument("--extreme-drugs", type=int, default=10)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def normalize_name(value):
    return str(value).strip().upper().replace("-", "_").replace(" ", "_")


def canonical_hallmark(value):
    name = normalize_name(value)
    changed = True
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
    while changed:
        changed = False
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                changed = True
    return name


def find_column(columns, candidates):
    lookup = {normalize_name(c): c for c in columns}
    for candidate in candidates:
        if normalize_name(candidate) in lookup:
            return lookup[normalize_name(candidate)]
    return None


def identify_lincs_drug_col(df):
    col = find_column(
        df.columns,
        ["drug", "pert_iname", "compound", "compound_name", "drug_name"],
    )
    if col is None:
        raise KeyError("Could not identify the LINCS drug column.")
    return col


def ensure_outputs(outdir, overwrite):
    names = [
        "baseline_theta_prime_scores.parquet",
        "drug_aware_compact_scores.parquet",
        "combined_scores.parquet",
        "per_patient_discrimination.csv",
        "score_discrimination_summary.csv",
        "selected_patient_extremes.csv",
        "run_metadata.json",
    ]
    existing = [outdir / n for n in names if (outdir / n).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "21D outputs already exist:\n"
            + "\n".join(str(p.resolve()) for p in existing)
            + "\nUse --overwrite only if replacement is intentional."
        )
    outdir.mkdir(parents=True, exist_ok=True)


def load_finalists(manifest):
    result = {}
    for item in manifest["finalists"]:
        config = item["configuration"]
        model_path = Path(item["model_file"])
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        result[config] = {
            "model": joblib.load(model_path),
            "feature_columns": item["feature_columns"],
            "model_path": model_path,
        }

    required = {"baseline_theta_prime", "drug_aware_compact"}
    missing = required.difference(result)
    if missing:
        raise RuntimeError(f"Missing finalist(s): {sorted(missing)}")
    return result


def align_hallmarks(patients, lincs, manifest, lincs_drug_col):
    hallmark_names = manifest["hallmark_names"]
    pmap = {canonical_hallmark(c): c for c in patients.columns}
    lmap = {
        canonical_hallmark(c): c
        for c in lincs.columns
        if c != lincs_drug_col
    }

    missing_p = [h for h in hallmark_names if h not in pmap]
    missing_l = [h for h in hallmark_names if h not in lmap]
    if missing_p or missing_l:
        raise RuntimeError(
            "Hallmark alignment failed.\n"
            f"Missing patient: {missing_p[:10]}\n"
            f"Missing LINCS: {missing_l[:10]}"
        )

    return (
        hallmark_names,
        [pmap[h] for h in hallmark_names],
        [lmap[h] for h in hallmark_names],
    )


def clinical_matrix(patient_row, clinical_cols, n_drugs):
    vals = []
    for col in clinical_cols:
        if col not in patient_row.index:
            raise KeyError(f"Clinical source column missing: {col}")
        vals.append(float(patient_row[col]))
    arr = np.tile(np.asarray(vals, dtype=float), (n_drugs, 1))
    return pd.DataFrame(
        arr,
        columns=[f"CLIN__{c}" for c in clinical_cols],
    )


def score_patient(
    patient_id,
    patient_row,
    drug_names,
    theta_cols,
    delta_matrix,
    hallmark_names,
    clinical_cols,
    trg,
    standardization,
    finalists,
):
    n_drugs = len(drug_names)

    theta_vec = patient_row[theta_cols].to_numpy(dtype=float)
    theta = np.tile(theta_vec, (n_drugs, 1))

    theta_mean = np.asarray(
        [standardization["theta_mean"][h] for h in hallmark_names],
        dtype=float,
    )
    theta_sd = np.asarray(
        [standardization["theta_sd"][h] for h in hallmark_names],
        dtype=float,
    )
    delta_mean = np.asarray(
        [standardization["delta_mean"][h] for h in hallmark_names],
        dtype=float,
    )
    delta_sd = np.asarray(
        [standardization["delta_sd"][h] for h in hallmark_names],
        dtype=float,
    )

    z_theta = (theta - theta_mean) / theta_sd
    z_delta = (delta_matrix - delta_mean) / delta_sd

    gate = 1.0 + float(trg["gate_alpha"]) * np.tanh(
        (-z_theta * z_delta) / float(trg["gate_tau"])
    )
    gate = np.clip(
        gate,
        float(trg["gate_min"]),
        float(trg["gate_max"]),
    )

    effective = gate * delta_matrix
    theta_prime = theta + float(trg["transition_alpha"]) * effective

    theta_df = pd.DataFrame(
        theta,
        columns=[f"THETA__{h}" for h in hallmark_names],
    )
    eff_df = pd.DataFrame(
        effective,
        columns=[f"EFFECTIVE_DELTA__{h}" for h in hallmark_names],
    )
    tp_df = pd.DataFrame(
        theta_prime,
        columns=[f"THETA_PRIME__{h}" for h in hallmark_names],
    )
    clin_df = clinical_matrix(patient_row, clinical_cols, n_drugs)

    frames = {
        "baseline_theta_prime": pd.concat([clin_df, tp_df], axis=1),
        "drug_aware_compact": pd.concat([clin_df, theta_df, eff_df], axis=1),
    }

    out = pd.DataFrame(
        {
            "patient_id": str(patient_id),
            "drug": drug_names,
        }
    )

    for config in ["baseline_theta_prime", "drug_aware_compact"]:
        required = finalists[config]["feature_columns"]
        frame = frames[config]
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise RuntimeError(
                f"{config}: reconstructed feature(s) missing: {missing[:15]}"
            )
        X = frame.loc[:, required]
        out[f"score__{config}"] = finalists[config]["model"].predict_proba(X)[:, 1]

    return out


def per_patient_metrics(scores, score_col, config):
    rows = []
    for patient_id, group in scores.groupby("patient_id", sort=False):
        values = group[score_col].to_numpy(dtype=float)
        q10, q25, q75, q90 = np.quantile(values, [0.10, 0.25, 0.75, 0.90])
        rows.append(
            {
                "patient_id": str(patient_id),
                "configuration": config,
                "n_drugs": int(len(values)),
                "score_mean": float(np.mean(values)),
                "score_sd": float(np.std(values, ddof=0)),
                "score_min": float(np.min(values)),
                "score_max": float(np.max(values)),
                "score_range": float(np.max(values) - np.min(values)),
                "iqr": float(q75 - q25),
                "q90_q10_span": float(q90 - q10),
                "unique_score_fraction": float(
                    len(np.unique(np.round(values, 12))) / len(values)
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize(per_patient):
    records = []
    metrics = [
        "score_sd",
        "score_range",
        "iqr",
        "q90_q10_span",
        "unique_score_fraction",
    ]

    for config, group in per_patient.groupby("configuration"):
        row = {
            "configuration": config,
            "patients": int(group["patient_id"].nunique()),
            "median_drugs_per_patient": float(group["n_drugs"].median()),
        }
        for metric in metrics:
            row[f"median_{metric}"] = float(group[metric].median())
            row[f"mean_{metric}"] = float(group[metric].mean())

        row["patients_sd_below_0.01"] = int(
            (group["score_sd"] < 0.01).sum()
        )
        row["patients_range_below_0.10"] = int(
            (group["score_range"] < 0.10).sum()
        )
        records.append(row)

    return pd.DataFrame(records)


def selected_extremes(
    scores,
    per_patient,
    extreme_patients,
    extreme_drugs,
):
    rows = []

    for config, group in per_patient.groupby("configuration"):
        score_col = f"score__{config}"
        selected = pd.concat(
            [
                group.nsmallest(extreme_patients, "score_range").assign(
                    patient_range_group="smallest_range"
                ),
                group.nlargest(extreme_patients, "score_range").assign(
                    patient_range_group="largest_range"
                ),
            ],
            ignore_index=True,
        )

        for _, info in selected.iterrows():
            patient_id = str(info["patient_id"])
            subset = scores.loc[
                scores["patient_id"].astype(str) == patient_id
            ].copy()

            for rank_group, frame in [
                ("bottom", subset.nsmallest(extreme_drugs, score_col)),
                ("top", subset.nlargest(extreme_drugs, score_col)),
            ]:
                frame = frame.copy()
                frame["configuration"] = config
                frame["patient_range_group"] = info[
                    "patient_range_group"
                ]
                frame["rank_group"] = rank_group
                frame["rank_within_group"] = np.arange(1, len(frame) + 1)
                frame["patient_score_range"] = float(info["score_range"])

                rows.append(
                    frame[
                        [
                            "patient_id",
                            "drug",
                            "configuration",
                            score_col,
                            "patient_range_group",
                            "rank_group",
                            "rank_within_group",
                            "patient_score_range",
                        ]
                    ].rename(columns={score_col: "score"})
                )

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    args = parse_args()
    start = time.time()

    for p in [
        args.patients,
        args.lincs,
        args.feature_manifest,
        args.build_metadata,
        args.finalists_manifest,
    ]:
        if not p.exists():
            raise FileNotFoundError(p.resolve())

    ensure_outputs(args.outdir, args.overwrite)

    print("=" * 100)
    print("21D — SCORE ALL PATIENT × LINCS DRUG PAIRS WITH BOTH FINALISTS")
    print("=" * 100)

    patients = pd.read_parquet(args.patients)
    lincs = pd.read_parquet(args.lincs)
    manifest = U.load_json(args.feature_manifest)
    metadata = U.load_json(args.build_metadata)
    finalists_manifest = U.load_json(args.finalists_manifest)
    finalists = load_finalists(finalists_manifest)

    lincs_drug_col = identify_lincs_drug_col(lincs)
    hallmark_names, theta_cols, lincs_h_cols = align_hallmarks(
        patients,
        lincs,
        manifest,
        lincs_drug_col,
    )

    clinical_cols = manifest["source_clinical_columns"]
    trg = metadata["trg_parameters"]
    standardization = metadata["standardization"]

    delta_matrix = lincs[lincs_h_cols].to_numpy(dtype=float)
    drug_names = lincs[lincs_drug_col].astype(str).to_numpy()

    if np.isnan(delta_matrix).any():
        raise RuntimeError("LINCS perturbation matrix contains missing values.")

    n_patients = len(patients)
    n_drugs = len(lincs)
    expected = n_patients * n_drugs

    print(f"Patients:                {n_patients}")
    print(f"LINCS drugs:             {n_drugs}")
    print(f"Pairs per finalist:      {expected:,}")
    print(f"Hallmarks:               {len(hallmark_names)}")
    print(f"Clinical source columns: {len(clinical_cols)}")
    print("-" * 100)

    chunks = []
    batch_size = max(1, args.patient_batch_size)

    for batch_start in range(0, n_patients, batch_size):
        batch_stop = min(batch_start + batch_size, n_patients)
        batch = []

        for pos in range(batch_start, batch_stop):
            patient_row = patients.iloc[pos]
            patient_id = patients.index[pos]

            batch.append(
                score_patient(
                    patient_id=patient_id,
                    patient_row=patient_row,
                    drug_names=drug_names,
                    theta_cols=theta_cols,
                    delta_matrix=delta_matrix,
                    hallmark_names=hallmark_names,
                    clinical_cols=clinical_cols,
                    trg=trg,
                    standardization=standardization,
                    finalists=finalists,
                )
            )

        chunks.append(pd.concat(batch, ignore_index=True))
        print(
            f"Processed patients {batch_start + 1:>4}-{batch_stop:>4}/"
            f"{n_patients} | elapsed {(time.time() - start) / 60.0:.1f} min",
            flush=True,
        )

    combined = pd.concat(chunks, ignore_index=True)

    if len(combined) != expected:
        raise RuntimeError(
            f"Expected {expected:,} rows, found {len(combined):,}."
        )

    combined_path = args.outdir / "combined_scores.parquet"
    combined.to_parquet(combined_path, index=False)

    baseline = combined[
        ["patient_id", "drug", "score__baseline_theta_prime"]
    ].rename(columns={"score__baseline_theta_prime": "score"})
    compact = combined[
        ["patient_id", "drug", "score__drug_aware_compact"]
    ].rename(columns={"score__drug_aware_compact": "score"})

    baseline_path = args.outdir / "baseline_theta_prime_scores.parquet"
    compact_path = args.outdir / "drug_aware_compact_scores.parquet"
    baseline.to_parquet(baseline_path, index=False)
    compact.to_parquet(compact_path, index=False)

    per_patient = pd.concat(
        [
            per_patient_metrics(
                combined,
                "score__baseline_theta_prime",
                "baseline_theta_prime",
            ),
            per_patient_metrics(
                combined,
                "score__drug_aware_compact",
                "drug_aware_compact",
            ),
        ],
        ignore_index=True,
    )
    per_patient_path = args.outdir / "per_patient_discrimination.csv"
    per_patient.to_csv(per_patient_path, index=False)

    summary = summarize(per_patient)
    summary_path = args.outdir / "score_discrimination_summary.csv"
    summary.to_csv(summary_path, index=False)

    extremes = selected_extremes(
        combined,
        per_patient,
        extreme_patients=args.extreme_patients,
        extreme_drugs=args.extreme_drugs,
    )
    extremes_path = args.outdir / "selected_patient_extremes.csv"
    extremes.to_csv(extremes_path, index=False)

    U.save_json(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "patients": int(n_patients),
            "lincs_drugs": int(n_drugs),
            "pairs_per_finalist": int(expected),
            "trg_parameters": trg,
            "patient_identity": (
                "Original patient parquet row index converted to string."
            ),
            "elapsed_minutes": float((time.time() - start) / 60.0),
            "outputs": {
                "combined_scores": str(combined_path.resolve()),
                "baseline_scores": str(baseline_path.resolve()),
                "compact_scores": str(compact_path.resolve()),
                "per_patient_discrimination": str(per_patient_path.resolve()),
                "summary": str(summary_path.resolve()),
                "selected_patient_extremes": str(extremes_path.resolve()),
            },
        },
        args.outdir / "run_metadata.json",
    )

    print()
    print("=" * 100)
    print("WITHIN-PATIENT SCORE DISCRIMINATION")
    print("=" * 100)
    cols = [
        "configuration",
        "median_score_sd",
        "median_score_range",
        "median_iqr",
        "median_q90_q10_span",
        "median_unique_score_fraction",
        "patients_sd_below_0.01",
        "patients_range_below_0.10",
    ]
    print(summary[cols].to_string(index=False))
    print("-" * 100)
    print(f"[OK] {combined_path.resolve()}")
    print(f"[OK] {baseline_path.resolve()}")
    print(f"[OK] {compact_path.resolve()}")
    print(f"[OK] {per_patient_path.resolve()}")
    print(f"[OK] {summary_path.resolve()}")
    print(f"[OK] {extremes_path.resolve()}")
    print("=" * 100)


if __name__ == "__main__":
    main()
