#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
24f_pdt_trg_fold_stability_diagnostic.py

Post hoc fold-level stability diagnostic for the ORIGINAL PDT
patient-drug transition-reversal gate (TRG) under the strict OOF protocol.

WHY
---
The strict OOF PDT-TRG analysis produced a significant pooled protocol
coherence signal. This diagnostic asks whether that result is broadly
supported across folds or is driven by a single fold, and whether any
full-library ranking collapse is attributable to the learned intervention
feature block or to probability calibration.

For every gate variant and outer fold, this script:
  1) reuses the exact 24D patient-to-fold assignment;
  2) reuses the exact hyperparameters selected in 24D;
  3) refits the Elastic-Net base model on outer-training patients only;
  4) recreates the group-safe calibration layer;
  5) counts nonzero coefficients among the 50 EFFECTIVE_DELTA features;
  6) records L1/L2 norms of those intervention coefficients;
  7) scores the complete LINCS library for held-out patients;
  8) compares recreated calibrated probabilities with the saved strict-OOF
     scores as a hard reproducibility check;
  9) computes raw vs calibrated within-patient score collapse diagnostics;
 10) computes fold-specific raw and calibrated protocol AUROC and Hit@500 gap;
 11) computes pooled and leave-one-fold-out protocol AUROC for Real.

This is a diagnostic only. It does not alter the frozen gate, model-selection
rule, OOF rankings, or clinical-coherence results.

Expected project files
----------------------
Original 24A:
  results/gating/drug_aware_utility/24_final_gate_ablation/24a_tables/

Strict PDT-TRG 24D:
  results/gating/drug_aware_utility/24_final_gate_ablation/
      24d_oof_full_library_strict/

Strict PDT-TRG 24E:
  results/gating/drug_aware_utility/24_final_gate_ablation/
      24e_oof_clinical_coherence_strict/

This script imports helper functions from:
  scripts/gating/drug_aware_utility/
      24d_pdt_trg_build_oof_full_library_rankings_fixed_v3.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


BASE = Path("results/gating/drug_aware_utility/24_final_gate_ablation")
DEFAULT_24A = BASE / "24a_tables"
DEFAULT_24D = BASE / "24d_oof_full_library_strict"
DEFAULT_24E = BASE / "24e_oof_clinical_coherence_strict"
DEFAULT_OUT = BASE / "24f_fold_stability_diagnostic_strict"

DEFAULT_PATIENTS = Path(
    "data/processed/frozen/pdt_primary_987_with_obsdrug.parquet"
)
DEFAULT_LINCS = Path(
    "data/processed/lincs/"
    "lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet"
)

VARIANTS = (
    "real_gate",
    "shuffled_gate",
    "average_gate",
    "no_gate",
)

COEF_EPS = 1e-12
REPRO_TOL = 1e-6
TOP_K = 500


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fold-level intervention-coefficient and clinical-stability "
            "diagnostic for strict OOF original PDT-TRG."
        )
    )
    p.add_argument("--input-dir", type=Path, default=DEFAULT_24A)
    p.add_argument("--oof-dir", type=Path, default=DEFAULT_24D)
    p.add_argument("--clinical-dir", type=Path, default=DEFAULT_24E)
    p.add_argument("--patients", type=Path, default=DEFAULT_PATIENTS)
    p.add_argument("--lincs", type=Path, default=DEFAULT_LINCS)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--calibration-splits", type=int, default=4)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--coef-eps", type=float, default=COEF_EPS)
    p.add_argument("--repro-tolerance", type=float, default=REPRO_TOL)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_24d_module():
    path = (
        Path(__file__).resolve().parent
        / "24d_pdt_trg_build_oof_full_library_rankings_fixed_v3.py"
    )
    if not path.exists():
        raise FileNotFoundError(
            "Could not locate the strict PDT-TRG 24D implementation beside "
            f"this script: {path}"
        )

    spec = importlib.util.spec_from_file_location("pdt_trg_24d_for_24f", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


M = load_24d_module()
U = M.U


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    ok = np.isfinite(score)
    y = y[ok]
    score = score[ok]
    if len(y) == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def gap_at_k(y: np.ndarray, rank: np.ndarray, k: int) -> float:
    y = np.asarray(y, dtype=int)
    rank = np.asarray(rank, dtype=float)
    hit = (rank <= k).astype(float)
    if not (y == 1).any() or not (y == 0).any():
        return float("nan")
    return float(hit[y == 1].mean() - hit[y == 0].mean())


def tie_aware_midrank_desc(values: np.ndarray) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=float))
        .rank(method="average", ascending=False)
        .to_numpy(dtype=float)
    )


def load_best_params(oof_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    path = oof_dir / "hyperparameter_history.json"
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    out = {}
    for r in records:
        key = (str(r["gate_variant"]), int(r["outer_fold"]))
        out[key] = dict(r["best_params"])

    expected = {(v, fold) for v in VARIANTS for fold in range(1, 6)}
    missing = sorted(expected - set(out))
    if missing:
        raise RuntimeError(
            "Missing 24D hyperparameter records: "
            + ", ".join(map(str, missing[:10]))
        )
    return out


def extract_intervention_coefficients(
    calibrated_model,
    feature_cols: list[str],
    eff_cols: list[str],
    eps: float,
) -> dict[str, Any]:
    base = calibrated_model.base_estimator
    if not hasattr(base, "named_steps"):
        raise RuntimeError("Expected sklearn Pipeline as calibrated base estimator.")

    model = base.named_steps.get("model")
    if model is None or not hasattr(model, "coef_"):
        raise RuntimeError("Elastic-Net logistic model coefficients unavailable.")

    coef = np.asarray(model.coef_[0], dtype=float)
    if len(coef) != len(feature_cols):
        raise RuntimeError(
            f"Coefficient length {len(coef)} != feature count {len(feature_cols)}."
        )

    pos = {c: i for i, c in enumerate(feature_cols)}
    idx = [pos[c] for c in eff_cols]
    eff = coef[idx]

    nz = np.abs(eff) > float(eps)
    return {
        "effective_nonzero": int(nz.sum()),
        "effective_total": int(len(eff)),
        "effective_l1": float(np.abs(eff).sum()),
        "effective_l2": float(np.sqrt(np.square(eff).sum())),
        "effective_max_abs": float(np.abs(eff).max()),
        "effective_coefficients": eff,
    }


def calibrator_slope(calibrated_model) -> float:
    cal = calibrated_model.calibrator
    if cal is None:
        return float("nan")
    return float(np.asarray(cal.coef_).reshape(-1)[0])


def build_protocol_key_map(clinical_dir: Path) -> dict[str, list[str]]:
    p = clinical_dir / "protocol_patient_mapping.csv"
    df = pd.read_csv(p).copy()
    df["patient_id"] = df["patient_id"].map(M.normalize_patient_id)

    out = {}
    for _, row in df.iterrows():
        keys = [
            x for x in str(row["mapped_protocol_drug_keys"]).split(";")
            if x and x.lower() != "nan"
        ]
        out[str(row["patient_id"])] = keys

    if len(out) != 624:
        raise RuntimeError(
            f"Expected 624 protocol patient mappings; found {len(out)}."
        )
    return out


def make_full_library_features(
    observed_row: pd.Series,
    variant: str,
    feature_cols: list[str],
    base_cols: list[str],
    eff_cols: list[str],
    patient_index: dict[str, int],
    delta_all: np.ndarray,
    z_theta_all: np.ndarray,
    z_delta_all: np.ndarray,
    average_gate: np.ndarray,
    donor_index: np.ndarray,
    trg: dict[str, Any],
) -> pd.DataFrame:
    pid = M.normalize_patient_id(observed_row["patient_id"])
    pidx = patient_index[pid]

    base = M.coerce_patient_base_features(observed_row, base_cols)
    base_matrix = np.repeat(base[None, :], repeats=len(delta_all), axis=0)

    effective = M.effective_all_drugs_for_patient(
        variant=variant,
        pidx=pidx,
        delta_all=delta_all,
        z_theta_all=z_theta_all,
        z_delta_all=z_delta_all,
        average_gate=average_gate,
        donor_index=donor_index,
        trg=trg,
    )

    expected_order = base_cols + eff_cols
    X = pd.DataFrame(
        np.concatenate([base_matrix, effective], axis=1),
        columns=expected_order,
    )
    if feature_cols != expected_order:
        X = X[feature_cols]
    return X


def main() -> None:
    args = parse_args()

    required = [
        args.input_dir / "gate_ablation_manifest.json",
        args.input_dir / "average_gate_by_drug.parquet",
        args.input_dir / "shuffled_patient_mapping.csv",
        args.oof_dir / "fold_assignments.csv",
        args.oof_dir / "hyperparameter_history.json",
        args.clinical_dir / "protocol_patient_mapping.csv",
        args.clinical_dir / "protocol_per_patient.csv",
        args.patients,
        args.lincs,
    ]
    for v in VARIANTS:
        required += [
            args.input_dir / f"{v}_observed_pairs.parquet",
            args.oof_dir / f"{v}_oof_full_library_scores.parquet",
        ]

    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(f"  - {p}" for p in missing)
        )

    if args.outdir.exists() and any(args.outdir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{args.outdir} already has outputs. Use --overwrite intentionally."
        )
    args.outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print("24F-PDT-TRG — STRICT OOF FOLD / INTERVENTION / CALIBRATION STABILITY DIAGNOSTIC")
    print("=" * 118)
    print(f"24A tables   : {args.input_dir}")
    print(f"24D strict   : {args.oof_dir}")
    print(f"24E clinical : {args.clinical_dir}")
    print(f"Output       : {args.outdir}")
    print("-" * 118)

    manifest = M.load_json(args.input_dir / "gate_ablation_manifest.json")
    tables = {
        v: pd.read_parquet(args.input_dir / f"{v}_observed_pairs.parquet").copy()
        for v in VARIANTS
    }

    (
        feature_cols,
        clin_cols,
        theta_cols,
        eff_cols,
        label_col,
    ) = M.validate_observed_tables(tables, manifest)
    base_cols = clin_cols + theta_cols

    patients = pd.read_parquet(args.patients).copy()
    lincs = pd.read_parquet(args.lincs).copy()
    drug_col = M.identify_lincs_drug_col(lincs)

    hallmark_names, patient_h_cols, lincs_h_cols = M.build_pathway_alignment(
        manifest=manifest,
        theta_cols=theta_cols,
        eff_cols=eff_cols,
        patients=patients,
        lincs=lincs,
        lincs_drug_col=drug_col,
    )

    (
        theta_all,
        delta_all,
        z_theta_all,
        z_delta_all,
        patient_ids,
        patient_index,
    ) = M.build_frozen_state(
        patients=patients,
        lincs=lincs,
        manifest=manifest,
        patient_h_cols=patient_h_cols,
        lincs_h_cols=lincs_h_cols,
    )

    raw_drugs, drug_keys, lincs_index = M.build_lincs_lookup(lincs, drug_col)
    average_gate = M.load_average_gate(
        path=args.input_dir / "average_gate_by_drug.parquet",
        hallmark_names=hallmark_names,
        raw_drugs=raw_drugs,
        drug_keys=drug_keys,
    )
    donor_index, _ = M.load_shuffle_donor_index(
        path=args.input_dir / "shuffled_patient_mapping.csv",
        patient_index=patient_index,
    )
    trg = dict(manifest["trg_parameters"])

    # Exact frozen 24A reconstruction remains a hard precondition.
    reconstruction = M.perform_reconstruction_checks(
        tables=tables,
        patient_index=patient_index,
        lincs_index=lincs_index,
        delta_all=delta_all,
        z_theta_all=z_theta_all,
        z_delta_all=z_delta_all,
        average_gate=average_gate,
        donor_index=donor_index,
        trg=trg,
        eff_cols=eff_cols,
        tolerance=1e-5,
    )
    if not (reconstruction["status"] == "PASS").all():
        raise RuntimeError("24A reconstruction failed.")
    print("[PASS] Frozen original PDT 24A reconstruction verified.")

    tables, canonical = M.canonicalize_tables(tables, label_col)
    splits, assignments = M.load_exact_v0_splits(
        canonical=canonical,
        label_col=label_col,
        fold_path=args.oof_dir / "fold_assignments.csv",
    )
    print("[PASS] Exact strict-OOF fold assignments loaded.")

    params = load_best_params(args.oof_dir)
    protocol_keys = build_protocol_key_map(args.clinical_dir)

    calibrated_protocol = pd.read_csv(
        args.clinical_dir / "protocol_per_patient.csv"
    )
    calibrated_protocol["patient_id"] = calibrated_protocol["patient_id"].map(
        M.normalize_patient_id
    )

    # Saved calibrated OOF full-library files are loaded once per variant.
    saved_scores = {}
    for v in VARIANTS:
        df = pd.read_parquet(
            args.oof_dir / f"{v}_oof_full_library_scores.parquet"
        )
        df["patient_id"] = df["patient_id"].map(M.normalize_patient_id)
        df["drug_key"] = df["drug_key"].astype(str)
        saved_scores[v] = df

    fold_rows = []
    raw_protocol_rows = []
    repro_rows = []

    for variant in VARIANTS:
        print("\n" + "=" * 92)
        print(f"VARIANT: {variant}")
        print("=" * 92)

        table = tables[variant]

        for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
            best_params = params[(variant, fold_number)]
            print(
                f"\n  Fold {fold_number}: train={len(train_idx)} "
                f"held-out={len(test_idx)} | params={best_params}"
            )

            X = U.coerce_feature_frame(table, feature_cols).reset_index(drop=True)
            y = U.validate_binary_target(table[label_col]).reset_index(drop=True)
            groups = table["patient_id"].astype(str).reset_index(drop=True)

            X_train = X.iloc[train_idx].reset_index(drop=True)
            y_train = y.iloc[train_idx].reset_index(drop=True)
            groups_train = groups.iloc[train_idx].reset_index(drop=True)

            estimator, _ = U.build_estimator_and_grid(
                model_name="elastic_net",
                random_state=args.random_state,
                n_jobs=args.n_jobs,
                full_search=False,
            )
            estimator.set_params(**best_params)

            calibrated = U.fit_probability_calibrated_model(
                best_estimator=estimator,
                X=X_train,
                y=y_train,
                groups=groups_train,
                feature_columns=feature_cols,
                model_name="elastic_net",
                configuration_name=variant,
                calibration_splits=args.calibration_splits,
                random_state=args.random_state,
                metadata={
                    "diagnostic": "24f_pdt_trg_fold_stability",
                    "outer_fold": fold_number,
                },
            )

            coef = extract_intervention_coefficients(
                calibrated_model=calibrated,
                feature_cols=feature_cols,
                eff_cols=eff_cols,
                eps=args.coef_eps,
            )
            slope = calibrator_slope(calibrated)

            raw_ranges = []
            cal_ranges = []
            raw_all_tied = 0
            cal_all_tied = 0
            max_repro_err = 0.0

            fold_saved = saved_scores[variant][
                saved_scores[variant]["outer_fold"] == fold_number
            ].copy()

            saved_by_pid = {
                pid: g.set_index("drug_key")["pcr_score"]
                for pid, g in fold_saved.groupby("patient_id", sort=False)
            }

            for ridx in np.asarray(test_idx, dtype=int):
                row = table.iloc[ridx]
                pid = M.normalize_patient_id(row["patient_id"])

                X_full = make_full_library_features(
                    observed_row=row,
                    variant=variant,
                    feature_cols=feature_cols,
                    base_cols=base_cols,
                    eff_cols=eff_cols,
                    patient_index=patient_index,
                    delta_all=delta_all,
                    z_theta_all=z_theta_all,
                    z_delta_all=z_delta_all,
                    average_gate=average_gate,
                    donor_index=donor_index,
                    trg=trg,
                )

                raw = calibrated.base_estimator.predict_proba(X_full)[:, 1]
                cal = calibrated.predict_proba(X_full)[:, 1]

                raw_ranges.append(float(np.max(raw) - np.min(raw)))
                cal_ranges.append(float(np.max(cal) - np.min(cal)))
                raw_all_tied += int(np.unique(raw).size == 1)
                cal_all_tied += int(np.unique(cal).size == 1)

                # Hard reproduction audit versus saved strict 24D scores.
                saved = saved_by_pid[pid]
                missing_keys = [k for k in drug_keys if k not in saved.index]
                if missing_keys:
                    raise RuntimeError(
                        f"{variant} fold {fold_number} patient {pid}: saved OOF "
                        f"scores missing drug keys {missing_keys[:5]}"
                    )
                saved_arr = saved.loc[drug_keys].to_numpy(dtype=float)
                err = float(np.max(np.abs(saved_arr - cal)))
                max_repro_err = max(max_repro_err, err)

                # Raw protocol coherence for this held-out patient.
                keys = protocol_keys[pid]
                idxs = [lincs_index[k] for k in keys if k in lincs_index]
                if not idxs:
                    raise RuntimeError(
                        f"{pid}: no mapped protocol keys available in LINCS."
                    )

                ranks = tie_aware_midrank_desc(raw)
                best_rank = float(np.min(ranks[idxs]))
                pct = (best_rank - 1.0) / (len(raw) - 1.0)
                raw_protocol_rows.append({
                    "variant": variant,
                    "patient_id": pid,
                    "pcr_binary": int(row[label_col]),
                    "outer_fold": fold_number,
                    "best_protocol_rank_mid_raw": best_rank,
                    "protocol_coherence_score_raw": float(1.0 - pct),
                })

            if max_repro_err > args.repro_tolerance:
                raise RuntimeError(
                    f"{variant} fold {fold_number}: recreated calibrated scores "
                    f"differ from saved 24D by max {max_repro_err:.3g}, exceeding "
                    f"tolerance {args.repro_tolerance:.3g}."
                )

            repro_rows.append({
                "variant": variant,
                "outer_fold": fold_number,
                "max_abs_saved_vs_recreated_calibrated": max_repro_err,
                "tolerance": args.repro_tolerance,
                "status": "PASS",
            })

            # Fold-specific raw clinical metric.
            rp = pd.DataFrame(raw_protocol_rows)
            rp = rp[
                (rp["variant"] == variant)
                & (rp["outer_fold"] == fold_number)
            ].copy()
            auc_raw = safe_auc(
                rp["pcr_binary"].to_numpy(),
                rp["protocol_coherence_score_raw"].to_numpy(),
            )
            gap500_raw = gap_at_k(
                rp["pcr_binary"].to_numpy(),
                rp["best_protocol_rank_mid_raw"].to_numpy(),
                TOP_K,
            )

            # Fold-specific calibrated clinical metric from frozen 24E.
            cp = calibrated_protocol[
                (calibrated_protocol["variant"] == variant)
                & (calibrated_protocol["outer_fold"] == fold_number)
            ].copy()
            auc_cal = safe_auc(
                cp["pcr_binary"].to_numpy(),
                cp["protocol_coherence_score"].to_numpy(),
            )
            gap500_cal = gap_at_k(
                cp["pcr_binary"].to_numpy(),
                cp["best_protocol_rank_mid"].to_numpy(),
                TOP_K,
            )

            fold_rows.append({
                "variant": variant,
                "outer_fold": fold_number,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "best_params": json.dumps(best_params, sort_keys=True),
                "effective_nonzero": coef["effective_nonzero"],
                "effective_total": coef["effective_total"],
                "effective_l1": coef["effective_l1"],
                "effective_l2": coef["effective_l2"],
                "effective_max_abs": coef["effective_max_abs"],
                "calibrator_slope": slope,
                "median_raw_score_range": float(np.median(raw_ranges)),
                "median_calibrated_score_range": float(np.median(cal_ranges)),
                "all_tied_patients_raw": int(raw_all_tied),
                "all_tied_patients_calibrated": int(cal_all_tied),
                "protocol_auc_raw": auc_raw,
                "protocol_auc_calibrated": auc_cal,
                "protocol_auc_cal_minus_raw": float(auc_cal - auc_raw),
                "protocol_hit500_gap_raw": gap500_raw,
                "protocol_hit500_gap_calibrated": gap500_cal,
                "max_abs_saved_vs_recreated_calibrated": max_repro_err,
            })

            print(
                f"    EFFECTIVE_DELTA nonzero="
                f"{coef['effective_nonzero']}/{coef['effective_total']} | "
                f"L1={coef['effective_l1']:.6g}"
            )
            print(
                f"    calibrator slope={slope:.6g} | "
                f"all-tied RAW={raw_all_tied}/{len(test_idx)} "
                f"CAL={cal_all_tied}/{len(test_idx)}"
            )
            print(
                f"    protocol AUROC RAW={auc_raw:.4f} "
                f"CAL={auc_cal:.4f} | "
                f"Hit@500 gap RAW={gap500_raw:.4f} CAL={gap500_cal:.4f}"
            )
            print(
                f"    saved-vs-recreated calibrated max error="
                f"{max_repro_err:.3g} [PASS]"
            )

    fold_df = pd.DataFrame(fold_rows)
    raw_protocol = pd.DataFrame(raw_protocol_rows)
    repro_df = pd.DataFrame(repro_rows)

    fold_df.to_csv(args.outdir / "fold_stability_summary.csv", index=False)
    raw_protocol.to_csv(args.outdir / "raw_protocol_per_patient.csv", index=False)
    repro_df.to_csv(args.outdir / "saved_score_reproduction_check.csv", index=False)

    # ------------------------------------------------------------------
    # Pooled and leave-one-fold-out stability
    # ------------------------------------------------------------------
    pooled_rows = []
    loo_rows = []

    for variant in VARIANTS:
        rp = raw_protocol[raw_protocol["variant"] == variant].copy()
        cp = calibrated_protocol[
            calibrated_protocol["variant"] == variant
        ].copy()

        pooled_rows.append({
            "variant": variant,
            "patients": int(len(cp)),
            "protocol_auc_raw": safe_auc(
                rp["pcr_binary"], rp["protocol_coherence_score_raw"]
            ),
            "protocol_auc_calibrated": safe_auc(
                cp["pcr_binary"], cp["protocol_coherence_score"]
            ),
            "protocol_hit500_gap_raw": gap_at_k(
                rp["pcr_binary"], rp["best_protocol_rank_mid_raw"], TOP_K
            ),
            "protocol_hit500_gap_calibrated": gap_at_k(
                cp["pcr_binary"], cp["best_protocol_rank_mid"], TOP_K
            ),
        })

        for omitted in range(1, 6):
            rsub = rp[rp["outer_fold"] != omitted]
            csub = cp[cp["outer_fold"] != omitted]
            loo_rows.append({
                "variant": variant,
                "omitted_fold": omitted,
                "patients": int(len(csub)),
                "protocol_auc_raw": safe_auc(
                    rsub["pcr_binary"],
                    rsub["protocol_coherence_score_raw"],
                ),
                "protocol_auc_calibrated": safe_auc(
                    csub["pcr_binary"],
                    csub["protocol_coherence_score"],
                ),
            })

    pooled_df = pd.DataFrame(pooled_rows)
    loo_df = pd.DataFrame(loo_rows)

    pooled_df.to_csv(args.outdir / "pooled_raw_vs_calibrated.csv", index=False)
    loo_df.to_csv(args.outdir / "leave_one_fold_out_protocol_auc.csv", index=False)

    # Real-vs-control fold AUROC differences.
    pair_rows = []
    real_fold = fold_df[fold_df["variant"] == "real_gate"].set_index("outer_fold")
    for control in ("shuffled_gate", "average_gate", "no_gate"):
        ctl_fold = fold_df[fold_df["variant"] == control].set_index("outer_fold")
        for fold in range(1, 6):
            pair_rows.append({
                "control": control,
                "outer_fold": fold,
                "real_auc_calibrated": float(
                    real_fold.loc[fold, "protocol_auc_calibrated"]
                ),
                "control_auc_calibrated": float(
                    ctl_fold.loc[fold, "protocol_auc_calibrated"]
                ),
                "real_minus_control_auc_calibrated": float(
                    real_fold.loc[fold, "protocol_auc_calibrated"]
                    - ctl_fold.loc[fold, "protocol_auc_calibrated"]
                ),
            })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(
        args.outdir / "real_vs_control_fold_auc_differences.csv",
        index=False,
    )

    # Compact decision summary.
    real = fold_df[fold_df["variant"] == "real_gate"].copy()
    real_loo = loo_df[loo_df["variant"] == "real_gate"].copy()
    decision = {
        "real_nonzero_effective_coefficients_by_fold": (
            real.sort_values("outer_fold")["effective_nonzero"].astype(int).tolist()
        ),
        "real_effective_l1_by_fold": (
            real.sort_values("outer_fold")["effective_l1"].astype(float).tolist()
        ),
        "real_calibrator_slopes_by_fold": (
            real.sort_values("outer_fold")["calibrator_slope"].astype(float).tolist()
        ),
        "real_protocol_auc_calibrated_by_fold": (
            real.sort_values("outer_fold")["protocol_auc_calibrated"].astype(float).tolist()
        ),
        "real_all_tied_patients_calibrated_by_fold": (
            real.sort_values("outer_fold")["all_tied_patients_calibrated"].astype(int).tolist()
        ),
        "real_leave_one_fold_out_auc_min": float(
            real_loo["protocol_auc_calibrated"].min()
        ),
        "real_leave_one_fold_out_auc_max": float(
            real_loo["protocol_auc_calibrated"].max()
        ),
        "reproduction_max_abs_error": float(
            repro_df["max_abs_saved_vs_recreated_calibrated"].max()
        ),
        "diagnostic_only": True,
        "used_to_modify_frozen_model": False,
    }
    (args.outdir / "decision_summary.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 118)
    print("REAL-GATE FOLD STABILITY")
    print("=" * 118)
    print(
        real[
            [
                "outer_fold",
                "effective_nonzero",
                "effective_l1",
                "calibrator_slope",
                "all_tied_patients_raw",
                "all_tied_patients_calibrated",
                "protocol_auc_raw",
                "protocol_auc_calibrated",
                "protocol_hit500_gap_calibrated",
            ]
        ].to_string(index=False)
    )

    print("\nPOOLED RAW vs CALIBRATED")
    print("-" * 118)
    print(pooled_df.to_string(index=False))

    print("\nREAL LEAVE-ONE-FOLD-OUT PROTOCOL AUROC")
    print("-" * 118)
    print(
        real_loo[
            ["omitted_fold", "patients", "protocol_auc_raw", "protocol_auc_calibrated"]
        ].to_string(index=False)
    )

    print("\nREAL vs CONTROL — FOLD-SPECIFIC CALIBRATED AUROC DIFFERENCE")
    print("-" * 118)
    print(pair_df.to_string(index=False))

    print("\n" + "=" * 118)
    print("24F-PDT-TRG COMPLETE")
    print("=" * 118)
    print(
        "Interpretation: use this as a post hoc stability diagnostic. "
        "A stable result is supported when Real retains intervention coefficients "
        "across folds, calibration preserves ranking, and pooled clinical coherence "
        "does not disappear when any single fold is omitted."
    )
    print(f"Results: {args.outdir}")
    print("=" * 118)


if __name__ == "__main__":
    main()
