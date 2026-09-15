#!/usr/bin/env python
"""
24c_score_all_patient_drug_pairs_gate_ablation.py

Score all 987 patients against all 3738 LINCS drugs for the four final
gate-ablation models trained in 24B.

Variants:
    real_gate
    no_gate
    average_gate
    shuffled_gate

The exact 24A average-gate table and shuffled patient mapping are reused.

Outputs
-------
results/gating/drug_aware_utility/24_final_gate_ablation/24c_scores/
    <variant>_scores.parquet
    combined_scores.parquet
    per_patient_discrimination.csv
    discrimination_summary.csv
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

VARIANTS = ("real_gate", "no_gate", "average_gate", "shuffled_gate")

DEFAULT_PATIENTS = Path(
    "data/processed/frozen/pdt_primary_987_with_obsdrug.parquet"
)
DEFAULT_LINCS = Path(
    "data/processed/lincs/"
    "lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet"
)
DEFAULT_24A = Path(
    "results/gating/drug_aware_utility/24_final_gate_ablation/24a_tables"
)
DEFAULT_24B = Path(
    "results/gating/drug_aware_utility/24_final_gate_ablation/24b_models"
)
DEFAULT_OUT = Path(
    "results/gating/drug_aware_utility/24_final_gate_ablation/24c_scores"
)


def load_utils():
    path = Path(__file__).with_name("21b_utils.py")
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("pdt_21b_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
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
        "--ablation-manifest",
        type=Path,
        default=DEFAULT_24A / "gate_ablation_manifest.json",
    )
    p.add_argument(
        "--average-gate",
        type=Path,
        default=DEFAULT_24A / "average_gate_by_drug.parquet",
    )
    p.add_argument(
        "--shuffle-map",
        type=Path,
        default=DEFAULT_24A / "shuffled_patient_mapping.csv",
    )
    p.add_argument(
        "--models-manifest",
        type=Path,
        default=DEFAULT_24B / "trained_models_manifest.json",
    )
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--patient-batch-size", type=int, default=20)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def normalize_name(value):
    return str(value).strip().upper().replace("-", "_").replace(" ", "_")


def canonical_hallmark(value):
    name = normalize_name(value)
    prefixes = (
        "THETA_PRIME__", "EFFECTIVE_DELTA__", "INTERACTION__",
        "DELTA_THETA__", "DELTA__", "DELTA_", "GATE__",
        "THETA__", "HALLMARK_",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                changed = True
    return name


def identify_lincs_drug_col(df):
    lookup = {normalize_name(c): c for c in df.columns}
    for candidate in ["drug", "pert_iname", "compound", "compound_name", "drug_name"]:
        hit = lookup.get(normalize_name(candidate))
        if hit is not None:
            return hit
    raise KeyError("Could not identify LINCS drug column.")


def ensure_outputs(outdir, overwrite):
    expected = [
        outdir / f"{variant}_scores.parquet" for variant in VARIANTS
    ] + [
        outdir / "combined_scores.parquet",
        outdir / "per_patient_discrimination.csv",
        outdir / "discrimination_summary.csv",
        outdir / "run_metadata.json",
    ]
    existing = [p for p in expected if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "24C outputs already exist:\n"
            + "\n".join(str(p.resolve()) for p in existing)
            + "\nUse --overwrite only intentionally."
        )
    outdir.mkdir(parents=True, exist_ok=True)


def load_models(manifest):
    models = {}
    for item in manifest["models"]:
        variant = item["variant"]
        model_path = Path(item["model_file"])
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        models[variant] = {
            "model": joblib.load(model_path),
            "feature_columns": item["feature_columns"],
        }
    missing = set(VARIANTS).difference(models)
    if missing:
        raise RuntimeError(f"Missing models: {sorted(missing)}")
    return models


def per_patient_metrics(scores, score_col, variant):
    rows = []
    for pid, group in scores.groupby("patient_id", sort=False):
        x = group[score_col].to_numpy(dtype=float)
        q10, q25, q75, q90 = np.quantile(x, [0.10, 0.25, 0.75, 0.90])
        rows.append(
            {
                "patient_id": str(pid),
                "variant": variant,
                "n_drugs": len(x),
                "score_sd": float(np.std(x, ddof=0)),
                "score_range": float(np.max(x) - np.min(x)),
                "iqr": float(q75 - q25),
                "q90_q10_span": float(q90 - q10),
                "unique_score_fraction": float(
                    len(np.unique(np.round(x, 12))) / len(x)
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    start = time.time()

    for p in [
        args.patients,
        args.lincs,
        args.ablation_manifest,
        args.average_gate,
        args.shuffle_map,
        args.models_manifest,
    ]:
        if not p.exists():
            raise FileNotFoundError(p.resolve())

    ensure_outputs(args.outdir, args.overwrite)

    patients = pd.read_parquet(args.patients)
    lincs = pd.read_parquet(args.lincs)
    ablation = U.load_json(args.ablation_manifest)
    model_manifest = U.load_json(args.models_manifest)
    models = load_models(model_manifest)
    average_gate_df = pd.read_parquet(args.average_gate)
    shuffle_map = pd.read_csv(args.shuffle_map)

    hallmark_names = ablation["hallmark_names"]
    clinical_cols = ablation["clinical_columns"]
    trg = ablation["trg_parameters"]
    standardization = ablation["standardization"]

    lincs_drug_col = identify_lincs_drug_col(lincs)
    pmap = {canonical_hallmark(c): c for c in patients.columns}
    lmap = {
        canonical_hallmark(c): c
        for c in lincs.columns
        if c != lincs_drug_col
    }
    theta_cols = [pmap[h] for h in hallmark_names]
    delta_cols = [lmap[h] for h in hallmark_names]

    patient_ids = patients.index.astype(str).to_numpy()
    donor_lookup = dict(
        zip(
            shuffle_map["target_patient_id"].astype(str),
            shuffle_map["donor_position"].astype(int),
        )
    )

    avg_gate_cols = [f"GATE__{h}" for h in hallmark_names]
    if any(c not in average_gate_df.columns for c in avg_gate_cols):
        raise RuntimeError("Average-gate columns are incomplete.")
    average_gate_matrix = average_gate_df[avg_gate_cols].to_numpy(dtype=float)

    theta_all = patients[theta_cols].to_numpy(dtype=float)
    delta_all = lincs[delta_cols].to_numpy(dtype=float)
    drug_names = lincs[lincs_drug_col].astype(str).to_numpy()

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

    z_theta_all = (theta_all - theta_mean) / theta_sd
    z_delta_all = (delta_all - delta_mean) / delta_sd

    print("=" * 104)
    print("24C — SCORE ALL PATIENT × DRUG PAIRS FOR FINAL GATE ABLATION")
    print("=" * 104)
    print(f"Patients: {len(patients)}")
    print(f"Drugs:    {len(lincs)}")
    print(f"Pairs/variant: {len(patients) * len(lincs):,}")
    print("-" * 104)

    chunks = []
    batch_size = max(1, args.patient_batch_size)

    for batch_start in range(0, len(patients), batch_size):
        batch_stop = min(batch_start + batch_size, len(patients))
        batch_rows = []

        for pos in range(batch_start, batch_stop):
            patient_id = str(patient_ids[pos])
            theta_vec = theta_all[pos]
            theta = np.tile(theta_vec, (len(lincs), 1))
            z_theta = np.tile(z_theta_all[pos], (len(lincs), 1))

            donor_pos = donor_lookup[patient_id]
            z_theta_shuffled = np.tile(
                z_theta_all[donor_pos], (len(lincs), 1)
            )

            real_gate = 1.0 + float(trg["gate_alpha"]) * np.tanh(
                (-z_theta * z_delta_all) / float(trg["gate_tau"])
            )
            real_gate = np.clip(
                real_gate,
                float(trg["gate_min"]),
                float(trg["gate_max"]),
            )
            no_gate = np.ones_like(real_gate)
            shuffled_gate = 1.0 + float(trg["gate_alpha"]) * np.tanh(
                (-z_theta_shuffled * z_delta_all) / float(trg["gate_tau"])
            )
            shuffled_gate = np.clip(
                shuffled_gate,
                float(trg["gate_min"]),
                float(trg["gate_max"]),
            )

            gates = {
                "real_gate": real_gate,
                "no_gate": no_gate,
                "average_gate": average_gate_matrix,
                "shuffled_gate": shuffled_gate,
            }

            clin_values = patients.iloc[pos][clinical_cols].to_numpy(dtype=float)
            clin = pd.DataFrame(
                np.tile(clin_values, (len(lincs), 1)),
                columns=[f"CLIN__{c}" for c in clinical_cols],
            )
            theta_df = pd.DataFrame(
                theta,
                columns=[f"THETA__{h}" for h in hallmark_names],
            )

            result = pd.DataFrame(
                {
                    "patient_id": patient_id,
                    "drug": drug_names,
                }
            )

            for variant in VARIANTS:
                effective = gates[variant] * delta_all
                effective_df = pd.DataFrame(
                    effective,
                    columns=[f"EFFECTIVE_DELTA__{h}" for h in hallmark_names],
                )
                frame = pd.concat([clin, theta_df, effective_df], axis=1)
                required = models[variant]["feature_columns"]
                missing = [c for c in required if c not in frame.columns]
                if missing:
                    raise RuntimeError(
                        f"{variant}: missing features {missing[:10]}"
                    )
                result[f"score__{variant}"] = (
                    models[variant]["model"]
                    .predict_proba(frame[required])[:, 1]
                )

            batch_rows.append(result)

        chunks.append(pd.concat(batch_rows, ignore_index=True))
        print(
            f"Processed patients {batch_start + 1:>4}-{batch_stop:>4}/"
            f"{len(patients)} | elapsed {(time.time() - start)/60:.1f} min",
            flush=True,
        )

    combined = pd.concat(chunks, ignore_index=True)
    expected = len(patients) * len(lincs)
    if len(combined) != expected:
        raise RuntimeError(f"Expected {expected:,} rows, found {len(combined):,}")

    combined.to_parquet(args.outdir / "combined_scores.parquet", index=False)

    per_patient_parts = []
    for variant in VARIANTS:
        score_file = args.outdir / f"{variant}_scores.parquet"
        out = combined[
            ["patient_id", "drug", f"score__{variant}"]
        ].rename(columns={f"score__{variant}": "score"})
        out.to_parquet(score_file, index=False)
        per_patient_parts.append(
            per_patient_metrics(combined, f"score__{variant}", variant)
        )

    per_patient = pd.concat(per_patient_parts, ignore_index=True)
    per_patient.to_csv(
        args.outdir / "per_patient_discrimination.csv",
        index=False,
    )

    summary_rows = []
    for variant, group in per_patient.groupby("variant"):
        summary_rows.append(
            {
                "variant": variant,
                "patients": int(group["patient_id"].nunique()),
                "median_score_sd": float(group["score_sd"].median()),
                "median_score_range": float(group["score_range"].median()),
                "median_iqr": float(group["iqr"].median()),
                "median_q90_q10_span": float(group["q90_q10_span"].median()),
                "median_unique_score_fraction": float(
                    group["unique_score_fraction"].median()
                ),
                "patients_sd_below_0.01": int(
                    (group["score_sd"] < 0.01).sum()
                ),
                "patients_range_below_0.10": int(
                    (group["score_range"] < 0.10).sum()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        args.outdir / "discrimination_summary.csv",
        index=False,
    )

    U.save_json(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "variants": list(VARIANTS),
            "patients": int(len(patients)),
            "drugs": int(len(lincs)),
            "pairs_per_variant": int(expected),
            "elapsed_minutes": float((time.time() - start) / 60.0),
        },
        args.outdir / "run_metadata.json",
    )

    print()
    print("=" * 104)
    print("24C WITHIN-PATIENT DISCRIMINATION SUMMARY")
    print("=" * 104)
    print(summary.to_string(index=False))
    print("=" * 104)


if __name__ == "__main__":
    main()
