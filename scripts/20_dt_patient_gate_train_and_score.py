#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
20_dt_patient_gate_train_and_score.py

Patient-specific gate g(x) (learned from patient baseline features) to modulate
drug-induced LINCS hallmark deltas, then score all drugs for all patients using
a fixed outcome model theta_prime (sklearn, typically calibrated).

Supports:
- patients parquet with or without patient_id (auto-create from row index)
- observed drug source:
    * explicit text column via --obs-drug-col (e.g., observed_drug_raw)
    * OR auto-detect DRUG__* one-hot columns
- theta_prime as either:
    * joblib dump of dict: {"model": ..., "feature_cols": ..., ...}
    * OR direct sklearn estimator with predict_proba and feature_names_in_

Outputs:
- patient_gate_net_theta_prime.pt (checkpoint dict + state_dict)
- patient_drug_scores_gated_theta_prime.parquet
- top_{K}_drugs_per_patient_gated_theta_prime.csv
"""

import os
import re
import json
import math
import argparse
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn


# ----------------------------
# Utils
# ----------------------------

def norm_drug(x: Any) -> str:
    x = str(x).lower().strip()
    x = re.sub(r"[_-]+", " ", x)
    x = re.sub(r"\s+", " ", x)
    return x


def ensure_patient_id(df: pd.DataFrame) -> pd.DataFrame:
    if "patient_id" not in df.columns:
        print("[WARN] No patient_id column found. Using row index as patient_id.")
        df = df.copy()
        df["patient_id"] = np.arange(len(df)).astype(int)
    return df


def load_theta(path: str):
    """
    Returns:
      theta_model: sklearn-like object with predict_proba
      theta_feature_names: list[str] or None
      pack: dict or None (if file contains metadata)
    """
    pack = joblib.load(path)
    if isinstance(pack, dict) and "model" in pack:
        theta = pack["model"]
        # Prefer explicit feature list if saved
        feat = pack.get("feature_cols", None)
        if feat is None and hasattr(theta, "feature_names_in_"):
            feat = list(theta.feature_names_in_)
        return theta, (list(feat) if feat is not None else None), pack
    else:
        theta = pack
        feat = list(theta.feature_names_in_) if hasattr(theta, "feature_names_in_") else None
        return theta, feat, None


def ensure_theta_columns(X: pd.DataFrame, theta_feature_names: Optional[List[str]]) -> pd.DataFrame:
    """
    Make X compatible with theta input columns:
    - add missing columns (0.0)
    - reorder to theta_feature_names
    - drop extra columns
    """
    if theta_feature_names is None:
        return X

    X2 = X.copy()
    missing = [c for c in theta_feature_names if c not in X2.columns]
    if missing:
        for c in missing:
            X2[c] = 0.0

    # reorder + drop extras
    X2 = X2[theta_feature_names]
    return X2


def pick_observed_drug_column(
    df: pd.DataFrame,
    lincs_drug_norm_set: set,
    obs_drug_col: Optional[str] = None,
) -> Tuple[str, pd.Series, pd.Series, pd.Series]:
    """
    Returns:
      obs_col_name,
      obs_drug_raw (Series),
      obs_drug_norm (Series),
      obs_drug_mapped_norm (Series with NaN for unmapped)
    """
    if obs_drug_col is not None:
        if obs_drug_col not in df.columns:
            raise ValueError(f"--obs-drug-col '{obs_drug_col}' not found in patients file.")
        obs_raw = df[obs_drug_col].astype(str)
        obs_norm = obs_raw.map(norm_drug)
        mapped = obs_norm.where(obs_norm.isin(lincs_drug_norm_set), np.nan)
        return obs_drug_col, obs_raw, obs_norm, mapped

    # Otherwise auto-detect DRUG__* columns (one-hot)
    drug_cols = [c for c in df.columns if c.startswith("DRUG__")]
    if not drug_cols:
        raise ValueError("No DRUG__* columns found. Provide --obs-drug-col explicitly.")

    # take argmax across DRUG__* for each row
    mat = df[drug_cols].to_numpy()
    idx = np.argmax(mat, axis=1)
    obs_raw = pd.Series([drug_cols[i].replace("DRUG__", "") for i in idx], index=df.index)
    obs_norm = obs_raw.map(norm_drug)
    mapped = obs_norm.where(obs_norm.isin(lincs_drug_norm_set), np.nan)
    return "DRUG__*", obs_raw, obs_norm, mapped


def to_numpy_float32(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    if not cols:
        return np.zeros((len(df), 0), dtype=np.float32)
    return df[cols].to_numpy(dtype=np.float32)


# ----------------------------
# Gate model
# ----------------------------

class GateNet(nn.Module):
    """
    Outputs g(x) in [0,1]^H where H is number of hallmark dimensions.
    We train it using a simple supervised objective on y with an aggregation
    (mean over dimensions) to get a scalar prediction.

    This keeps it differentiable and stable, while still producing per-hallmark
    gates for the digital twin perturbation.
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate vector in (0,1)
        return torch.sigmoid(self.net(x))


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", required=True, help="Patients parquet (baseline features + label + observed drug col)")
    ap.add_argument("--lincs", required=True, help="LINCS deltas parquet")
    ap.add_argument("--theta-prime", required=True, help="joblib for theta_prime outcome model")
    ap.add_argument("--label-col", default="pcr_binary", help="Binary label column in patients df")
    ap.add_argument("--obs-drug-col", default=None, help="Column with observed drug text (e.g., observed_drug_raw). If omitted, uses DRUG__*.")
    ap.add_argument("--hallmark-prefix", default="HALLMARK_", help="Prefix for hallmark baseline features in patients df")
    ap.add_argument("--delta-prefix", default="DELTA_HALLMARK_", help="Prefix for LINCS hallmark deltas in lincs df")
    ap.add_argument("--alpha", type=float, default=1.0, help="Perturbation strength multiplier")
    ap.add_argument("--epochs", type=int, default=40, help="Gate training epochs")
    ap.add_argument("--lr", type=float, default=1e-3, help="Gate learning rate")
    ap.add_argument("--batch-size", type=int, default=128, help="Gate training batch size")
    ap.add_argument("--topk", type=int, default=20, help="Top-K drugs per patient to export")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--chunk", type=int, default=200, help="Drug scoring chunk size")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ----------------------------
    # Load data
    # ----------------------------
    df = pd.read_parquet(args.patients)
    df = ensure_patient_id(df)

    lincs = pd.read_parquet(args.lincs)
    drugs = lincs["drug"].astype(str).tolist()

    # columns
    hallmark_cols = [c for c in df.columns if c.startswith(args.hallmark_prefix)]
    if not hallmark_cols:
        raise ValueError(f"No hallmark columns found with prefix {args.hallmark_prefix}")

    delta_cols = [c for c in lincs.columns if c.startswith(args.delta_prefix)]
    if not delta_cols:
        raise ValueError(f"No delta columns found with prefix {args.delta_prefix}")

    # sanity: hallmark dim should match delta dim
    H = len(hallmark_cols)
    if len(delta_cols) != H:
        print(f"[WARN] hallmark_cols={H} but delta_cols={len(delta_cols)}. "
              f"Proceeding, but make sure they align conceptually.")
        # We still proceed; the math below assumes same H.
        # If mismatch, you'll get shape errors later.

    deltas = lincs[delta_cols].to_numpy(dtype=np.float32)
    lincs_drug_norm_set = set(pd.Series(drugs).map(norm_drug).tolist())

    # observed drug mapping
    obs_col, obs_raw, obs_norm, obs_mapped = pick_observed_drug_column(
        df, lincs_drug_norm_set, args.obs_drug_col
    )
    df = df.copy()
    df["obs_raw"] = obs_raw
    df["obs_norm"] = obs_norm
    df["obs_mapped"] = obs_mapped

    print(f"[INFO] observed drug source: {obs_col}")
    mapped_mask = df["obs_mapped"].notna().to_numpy()
    print(f"[INFO] patients_total={len(df)} | mapped_obs={int(mapped_mask.sum())} | unmapped_obs={int((~mapped_mask).sum())}")

    # label
    if args.label_col not in df.columns:
        raise ValueError(f"label col '{args.label_col}' not found in patients df")
    y_all = pd.to_numeric(df[args.label_col], errors="coerce").fillna(0).astype(int).to_numpy()

    # ----------------------------
    # Load theta_prime + feature schema
    # ----------------------------
    theta, theta_feature_names, theta_pack = load_theta(args.theta_prime)

    # Build clinical cols for theta input:
    # If pack provides hallmark_cols/clinical_cols, use them. Otherwise infer from theta_feature_names.
    if isinstance(theta_pack, dict) and ("hallmark_cols" in theta_pack) and ("clinical_cols" in theta_pack):
        theta_hall = list(theta_pack["hallmark_cols"])
        theta_clin = list(theta_pack["clinical_cols"])
    else:
        # Use whatever theta was trained on (excluding label if present)
        if theta_feature_names is None:
            raise ValueError("theta_prime has no feature_names_in_ and no saved feature_cols. Re-save theta with feature_cols.")
        # split by prefix
        theta_hall = [c for c in theta_feature_names if c.startswith(args.hallmark_prefix)]
        theta_clin = [c for c in theta_feature_names if (c not in theta_hall)]

    # remove label if it was accidentally included in theta features
    theta_clin = [c for c in theta_clin if c != args.label_col]

    # Make sure these exist in df (missing will be created as zeros by ensure_theta_columns)
    # but for gate training input we will only use numeric columns that exist.

    # ----------------------------
    # Gate input columns (patient baseline only, numeric)
    # IMPORTANT: we EXCLUDE patient_id from gate inputs by default (prevents leakage + avoids mismatch bugs).
    # ----------------------------
    exclude_gate = set(["patient_id", args.label_col, "obs_raw", "obs_norm", "obs_mapped",
                        "observed_drug_raw", "observed_drug_norm", "observed_drug_mapped"])
    gate_in_cols = []

    # Start from theta hallmarks if present in df, else fallback to df hallmarks
    for c in theta_hall:
        if c in df.columns:
            gate_in_cols.append(c)
    if not gate_in_cols:
        gate_in_cols = hallmark_cols.copy()

    # Add numeric-ish clinical columns present in df (excluding patient_id)
    for c in theta_clin:
        if c in exclude_gate:
            continue
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            gate_in_cols.append(c)

    gate_in_cols = list(dict.fromkeys(gate_in_cols))  # preserve order, unique

    X_gate_all = to_numpy_float32(df, gate_in_cols)
    if np.isnan(X_gate_all).any():
        # simple impute for gate net stability
        col_medians = np.nanmedian(X_gate_all, axis=0)
        inds = np.where(np.isnan(X_gate_all))
        X_gate_all[inds] = col_medians[inds[1]]

    # ----------------------------
    # Gate training (supervised on y)
    # We train g(x) to predict y using mean(g) as scalar prediction.
    # ----------------------------
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    gate = GateNet(in_dim=X_gate_all.shape[1], out_dim=H).to(device)
    opt = torch.optim.Adam(gate.parameters(), lr=args.lr)
    bce = nn.BCELoss()

    print("[INFO] Training patient-specific gate g(x) ...")
    idx_train = np.where(mapped_mask)[0]  # only patients with mapped observed drug
    if len(idx_train) == 0:
        raise ValueError("No mapped observed drugs. Cannot train gate.")

    for ep in range(1, args.epochs + 1):
        np.random.shuffle(idx_train)
        losses = []
        for s in range(0, len(idx_train), args.batch_size):
            b = idx_train[s:s + args.batch_size]
            xb = torch.from_numpy(X_gate_all[b]).to(device)
            yb = torch.from_numpy(y_all[b].astype(np.float32)).to(device)

            g = gate(xb)  # (B,H) in (0,1)
            y_hat = g.mean(dim=1)  # scalar prediction in (0,1)
            loss = bce(y_hat, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(loss.item())

        if ep <= 5 or ep % 5 == 0 or ep == args.epochs:
            print(f"[EPOCH {ep:03d}] bce={float(np.mean(losses)):.6f}")

    # Save checkpoint (dict)
    gate_ckpt = {
        "state_dict": gate.state_dict(),
        "gate_in_cols": gate_in_cols,
        "hallmark_cols": hallmark_cols,
        "clinical_theta_cols": theta_clin,
        "alpha": float(args.alpha),
        "obs_drug_col": obs_col,
        "in_dim": int(X_gate_all.shape[1]),
        "out_dim": int(H),
    }
    out_gate = os.path.join(args.out_dir, "patient_gate_net_theta_prime.pt")
    torch.save(gate_ckpt, out_gate)
    print("[OK] saved gate:", out_gate)

    # ----------------------------
    # Score all drugs for all patients (gated)
    # ----------------------------
    print("[INFO] Scoring all drugs for all patients (gated)...")

    # baseline arrays
    XH_all = to_numpy_float32(df, hallmark_cols)  # (P,H)
    # clinical for theta input: build from theta_clin columns; any missing will be added as 0.0 later
    # here we only take those present and numeric; missing handled in ensure_theta_columns
    # But easiest is to construct DataFrame each time and call ensure_theta_columns.
    # We'll keep a numeric matrix for columns that exist in df:
    theta_clin_present = [c for c in theta_clin if (c in df.columns and pd.api.types.is_numeric_dtype(df[c]))]
    XC_present_all = to_numpy_float32(df, theta_clin_present)  # (P,Cpresent)

    with torch.no_grad():
        g_all = gate(torch.from_numpy(X_gate_all).to(device)).cpu().numpy().astype(np.float32)  # (P,H)

    rows = []
    P = len(df)
    Dn = len(drugs)
    chunk = int(args.chunk)

    # Decide theta feature ordering once (best effort)
    theta_cols = theta_feature_names
    if theta_cols is None and isinstance(theta_pack, dict) and "feature_cols" in theta_pack:
        theta_cols = list(theta_pack["feature_cols"])

    for j0 in range(0, Dn, chunk):
        j1 = min(Dn, j0 + chunk)
        d_chunk = deltas[j0:j1]  # (chunk,H)

        for k in range(j1 - j0):
            d = d_chunk[k]  # (H,)
            drugname = drugs[j0 + k]

            # digital twin hallmark state
            xh_prime = XH_all + args.alpha * (g_all * d[None, :])  # (P,H)

            # Build minimal DataFrame using columns we actually have:
            # - hallmarks always included
            # - clinical columns present included
            X_prime = np.concatenate([xh_prime, XC_present_all], axis=1)
            cols_prime = hallmark_cols + theta_clin_present
            batch_df = pd.DataFrame(X_prime, columns=cols_prime)

            # Ensure theta expects the right columns/order
            batch_df = ensure_theta_columns(batch_df, theta_cols)

            p = theta.predict_proba(batch_df)[:, 1].astype(np.float32)

            # store all patients
            for pid_val, prob in zip(df["patient_id"].to_numpy(), p):
                rows.append((int(pid_val), drugname, float(prob)))

        print(f"[INFO] Scored {j1}/{Dn} drugs ({100*j1/Dn:5.1f}%).")

    out_scores = os.path.join(args.out_dir, "patient_drug_scores_gated_theta_prime.parquet")
    out_topk = os.path.join(args.out_dir, f"top_{args.topk}_drugs_per_patient_gated_theta_prime.csv")

    out_df = pd.DataFrame(rows, columns=["patient_id", "drug", "pcr_score"])
    out_df.to_parquet(out_scores, index=False)

    t = (
        out_df.sort_values(["patient_id", "pcr_score"], ascending=[True, False])
        .groupby("patient_id", as_index=False)
        .head(args.topk)
    )
    t.to_csv(out_topk, index=False)

    print("[OK] wrote:", out_scores)
    print("[OK] wrote:", out_topk)


if __name__ == "__main__":
    main()