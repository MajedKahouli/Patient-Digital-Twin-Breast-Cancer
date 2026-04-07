# scripts/16_validation_protocol_set_enrichment.py
"""
Validation #2: Protocol-set (multi-positive) enrichment
=======================================================

Goal
----
Instead of treating each patient as having only 1 "true" drug (the observed drug),
we expand that into a small *protocol / mechanism set* (e.g., paclitaxel -> other taxanes;
ganetespib -> HSP90 inhibitors; neratinib -> ERBB/EGFR inhibitors; MK-2206 -> AKT/PI3K axis).

Then we test whether responders have their protocol-set ranked higher than non-responders.

Outputs
-------
- CSV per-patient table with: best_rank, best_rank_percentile, hit@K flags, set size, etc.
- CSV summary with AUROC + bootstrap CI + permutation p, plus hit@K gap permutation p.

Usage (PowerShell)
------------------
python -W ignore::FutureWarning scripts/16_validation_protocol_set_enrichment.py `
  --patients data/processed/frozen/pdt_primary_987.parquet `
  --scores data/processed/dt_sim/patient_drug_scores_stable_parquet `
  --lincs data/processed/lincs/lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet `
  --label-col pcr_binary `
  --topk 50,100,200,500 `
  --boot 2000 `
  --perm 2000 `
  --seed 0

Optional:
  --protocol-map data/processed/dt_sim/protocol_map.csv

protocol_map.csv format (one row per observed drug):
  observed_drug,protocol_drug
  paclitaxel,docetaxel
  paclitaxel,cabazitaxel
  ganetespib,tanespimycin
  ...

If --protocol-map is provided, it overrides/extends built-in defaults.
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# ----------------------------
# Helpers
# ----------------------------

def norm_name(x: str) -> str:
    x = str(x).lower().strip()
    x = re.sub(r"[_-]+", " ", x)
    x = re.sub(r"\s+", " ", x)
    return x


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def get_observed_drug_series(df_pat: pd.DataFrame) -> Tuple[pd.Series, str]:
    """
    Infer observed drug per patient.
    Priority:
      1) DRUG__* one-hot / indicator columns (take argmax if any > 0)
      2) else use 'arm' column
    Returns (observed_raw_series, source_string)
    """
    drug_cols = [c for c in df_pat.columns if c.startswith("DRUG__")]
    if drug_cols:
        M = df_pat[drug_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
        idx = M.argmax(axis=1)
        mx = M.max(axis=1)
        obs = [
            drug_cols[int(i)].replace("DRUG__", "") if mx[k] > 0 else None
            for k, i in enumerate(idx)
        ]
        return pd.Series(obs, index=df_pat.index), "DRUG__*"
    if "arm" in df_pat.columns:
        return df_pat["arm"].astype(str), "arm"
    raise ValueError("Could not infer observed drug: no DRUG__* columns and no 'arm' column.")


def load_scores(scores_path: str) -> pd.DataFrame:
    """
    Accept either:
      - a parquet file
      - a directory of parquet parts
    Must contain columns: patient_id, drug, and one of [score, pcr_score].
    """
    if os.path.isdir(scores_path):
        df = pd.read_parquet(scores_path)
    else:
        df = pd.read_parquet(scores_path)

    # normalize schema
    if "patient_id" not in df.columns:
        raise ValueError(f"scores missing patient_id. cols={df.columns.tolist()}")
    if "drug" not in df.columns:
        raise ValueError(f"scores missing drug. cols={df.columns.tolist()}")

    if "pcr_score" in df.columns:
        score_col = "pcr_score"
    elif "score" in df.columns:
        score_col = "score"
        df["pcr_score"] = df["score"]
        score_col = "pcr_score"
    else:
        raise ValueError(f"scores missing pcr_score/score. cols={df.columns.tolist()}")

    # keep minimal
    keep = ["patient_id", "drug", score_col]
    return df[keep].rename(columns={score_col: "pcr_score"})


def compute_dense_ranks(df_scores: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rank per patient for all drugs (descending pcr_score).
    Returns df with columns: patient_id, drug_norm, pcr_score, rank.
    """
    df = df_scores.copy()
    df["patient_id"] = df["patient_id"].astype(str)
    df["drug_norm"] = df["drug"].astype(str).map(norm_name)

    # Sort then assign rank via cumcount
    df = df.sort_values(["patient_id", "pcr_score"], ascending=[True, False], kind="mergesort")
    df["rank"] = df.groupby("patient_id").cumcount() + 1
    return df[["patient_id", "drug_norm", "pcr_score", "rank"]]


def bootstrap_auc(x: np.ndarray, y: np.ndarray, n: int, rng: np.random.Generator) -> Tuple[float, float, float]:
    aucs = []
    N = len(y)
    for _ in range(n):
        idx = rng.integers(0, N, size=N)
        yy = y[idx]
        xx = x[idx]
        # need both classes
        if len(np.unique(yy)) < 2:
            continue
        aucs.append(roc_auc_score(yy, xx))
    aucs = np.array(aucs, dtype=float)
    return float(np.mean(aucs)), float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))


def permutation_p_one_sided(x: np.ndarray, y: np.ndarray, observed_auc: float, n: int, rng: np.random.Generator) -> Tuple[float, float, float]:
    aucs = []
    for _ in range(n):
        yy = rng.permutation(y)
        if len(np.unique(yy)) < 2:
            continue
        aucs.append(roc_auc_score(yy, x))
    aucs = np.array(aucs, dtype=float)
    null_mean = float(np.mean(aucs))
    null_std = float(np.std(aucs))
    p = float((np.sum(aucs >= observed_auc) + 1.0) / (len(aucs) + 1.0))
    return p, null_mean, null_std


def permutation_p_gap(hit_r: np.ndarray, hit_n: np.ndarray, n: int, rng: np.random.Generator) -> float:
    """
    Permutation p-value (one-sided, greater) for difference in hit rate: mean(hit_r) - mean(hit_n).
    """
    observed = float(np.mean(hit_r) - np.mean(hit_n))
    all_hits = np.concatenate([hit_r, hit_n])
    labels = np.array([1] * len(hit_r) + [0] * len(hit_n), dtype=int)
    count = 0
    for _ in range(n):
        perm = rng.permutation(labels)
        hr = all_hits[perm == 1]
        hn = all_hits[perm == 0]
        gap = float(np.mean(hr) - np.mean(hn))
        if gap >= observed:
            count += 1
    return float((count + 1.0) / (n + 1.0))


# ----------------------------
# Protocol map (defaults)
# ----------------------------

def default_protocol_map() -> Dict[str, List[str]]:
    """
    Built-in "mechanism/protocol set" expansions (normalized names).
    These are breast-cancer-relevant and LINCS-friendly. We will later filter by LINCS availability.
    """
    return {
        # Taxanes / microtubules
        "paclitaxel": [
            "paclitaxel",
            "docetaxel",
            "cabazitaxel",
            "vincristine",
            "vinblastine",
            "vinorelbine",
            "colchicine",
            "nocodazole",
        ],
        # Pan-ERBB / EGFR family (neratinib is ERBB inhibitor)
        "neratinib": [
            "neratinib",
            "afatinib",
            "lapatinib",
            "gefitinib",
            "erlotinib",
            "canertinib",
            "dacomitinib",
            "osimertinib",
            "rociletinib",
            "vandetanib",
        ],
        # HSP90 inhibitors (ganetespib is HSP90 inhibitor)
        "ganetespib": [
            "ganetespib",
            "tanespimycin",
            "geldanamycin",
            "alvespimycin",
            "luminespib",
            "nvp auy922",
        ],
        # AKT/PI3K axis (MK-2206 is AKT inhibitor)
        "mk 2206": [
            "mk 2206",
            "mk2206",
            "ipatasertib",
            "capivasertib",
            "gsk 690693",
            "triciribine",
            "nvp bez235",     # PI3K/mTOR
            "gdc 0941",       # PI3K
            "wortmannin",     # PI3K
            "ly 294002",      # PI3K
            "pi 103",         # PI3K/mTOR
            "torin 1",        # mTOR
            "everolimus",     # mTOR
            "sirolimus",      # mTOR
        ],
    }


def load_protocol_map_csv(path: str) -> Dict[str, List[str]]:
    """
    CSV with columns: observed_drug, protocol_drug
    """
    df = pd.read_csv(path)
    if not {"observed_drug", "protocol_drug"}.issubset(df.columns):
        raise ValueError(f"protocol-map CSV must have columns observed_drug, protocol_drug. cols={df.columns.tolist()}")
    m: Dict[str, List[str]] = {}
    for _, r in df.iterrows():
        k = norm_name(r["observed_drug"])
        v = norm_name(r["protocol_drug"])
        m.setdefault(k, []).append(v)
    return m


def merge_protocol_maps(base: Dict[str, List[str]], extra: Dict[str, List[str]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {k: list(v) for k, v in base.items()}
    for k, vals in extra.items():
        out.setdefault(k, [])
        out[k].extend(vals)
    # unique each list preserving order
    for k in list(out.keys()):
        seen = set()
        dedup = []
        for v in out[k]:
            if v not in seen:
                seen.add(v)
                dedup.append(v)
        out[k] = dedup
    return out


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", required=True, help="Patients parquet (e.g., pdt_primary_987.parquet)")
    ap.add_argument("--scores", required=True, help="Scores parquet OR directory of parquet parts")
    ap.add_argument("--lincs", required=True, help="LINCS parquet with 'drug' column")
    ap.add_argument("--label-col", default="pcr_binary")
    ap.add_argument("--topk", default="50,100,200,500", help="Comma-separated Ks")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol-map", default=None, help="Optional CSV observed_drug,protocol_drug")
    ap.add_argument("--out-csv", default="data/processed/dt_sim/validation16_protocolset_table.csv")
    ap.add_argument("--out-summary", default="data/processed/dt_sim/validation16_protocolset_summary.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    Ks = [int(x.strip()) for x in args.topk.split(",") if x.strip()]

    print("Protocol-set Enrichment Validation")
    print("=================================")

    # Load patients
    dfp = pd.read_parquet(args.patients)
    if "patient_id" not in dfp.columns:
        dfp = dfp.copy()
        dfp["patient_id"] = dfp.index.astype(str)
        print("[WARN] No patient_id column found. Using row index as patient_id.")
    else:
        dfp["patient_id"] = dfp["patient_id"].astype(str)

    if args.label_col not in dfp.columns:
        raise ValueError(f"label-col '{args.label_col}' not in patients cols.")
    y = pd.to_numeric(dfp[args.label_col], errors="coerce").fillna(0).astype(int).to_numpy()

    obs_raw, obs_source = get_observed_drug_series(dfp)
    dfp["obs_raw"] = obs_raw.astype(str)

    # LINCS availability
    lincs = pd.read_parquet(args.lincs)
    if "drug" not in lincs.columns:
        raise ValueError("LINCS parquet must contain 'drug' column.")
    lincs_avail: Set[str] = set(lincs["drug"].astype(str).map(norm_name))

    dfp["obs_norm"] = dfp["obs_raw"].map(norm_name)
    dfp["obs_mapped"] = np.where(dfp["obs_norm"].isin(lincs_avail), dfp["obs_norm"], np.nan)
    mapped_mask = dfp["obs_mapped"].notna().to_numpy()
    n_total = len(dfp)
    n_mapped = int(mapped_mask.sum())
    n_unmapped = n_total - n_mapped

    print(f"patients_total={n_total} | mapped={n_mapped} | unmapped={n_unmapped}")
    print(f"observed_drug_source={obs_source}")
    print("mapped observed drugs counts (raw):")
    vc = dfp.loc[mapped_mask, "obs_raw"].value_counts()
    print(vc.to_string())

    # Protocol map
    proto = default_protocol_map()
    if args.protocol_map:
        extra = load_protocol_map_csv(args.protocol_map)
        proto = merge_protocol_maps(proto, extra)

    # Load scores and ranks
    dfs = load_scores(args.scores)
    df_rank = compute_dense_ranks(dfs)  # patient_id, drug_norm, pcr_score, rank
    n_drugs_per_patient = int(df_rank.groupby("patient_id").size().iloc[0])

    # For fast lookup: per patient, map drug_norm -> rank (only for protocol drugs)
    # We'll do a merge approach: build patient-protocol rows, then merge with df_rank.
    dfm = dfp.loc[mapped_mask, ["patient_id", "obs_raw", "obs_mapped", args.label_col]].copy()
    dfm = dfm.rename(columns={args.label_col: "y"})
    dfm["y"] = pd.to_numeric(dfm["y"], errors="coerce").fillna(0).astype(int)

    # Build protocol-set candidates per patient
    rows = []
    missing_proto_keys = 0
    for pid, obs_mapped in zip(dfm["patient_id"].tolist(), dfm["obs_mapped"].tolist()):
        key = str(obs_mapped)
        cand = proto.get(key, None)
        if cand is None:
            # fallback: identity set (just the observed drug)
            missing_proto_keys += 1
            cand = [key]
        # normalize + filter to LINCS avail
        cand_norm = [norm_name(c) for c in cand]
        cand_norm = [c for c in cand_norm if c in lincs_avail]
        # always ensure observed is included (if available)
        if key in lincs_avail and key not in cand_norm:
            cand_norm.append(key)
        # if empty after filtering, keep observed
        if not cand_norm and key in lincs_avail:
            cand_norm = [key]
        for d in cand_norm:
            rows.append((pid, key, d))

    dfproto = pd.DataFrame(rows, columns=["patient_id", "obs_mapped", "proto_drug"])
    dfproto["patient_id"] = dfproto["patient_id"].astype(str)

    # Merge to get rank of each protocol drug for each patient
    tmp = df_rank.rename(columns={"drug_norm": "proto_drug", "rank": "proto_rank", "pcr_score": "proto_score"})
    dfj = dfproto.merge(tmp, on=["patient_id", "proto_drug"], how="left")

    # Aggregate: best rank in protocol-set (min)
    agg = dfj.groupby(["patient_id", "obs_mapped"], as_index=False).agg(
        proto_set_size=("proto_drug", "nunique"),
        proto_rank_best=("proto_rank", "min"),
        proto_rank_median=("proto_rank", "median"),
    )

    out = dfm.merge(agg, on=["patient_id", "obs_mapped"], how="left")
    out["n_drugs"] = n_drugs_per_patient
    out["proto_rankpct_best"] = (out["proto_rank_best"] - 1) / (n_drugs_per_patient - 1)

    # Hit@K flags based on best rank
    for K in Ks:
        out[f"hit@{K}"] = (out["proto_rank_best"] <= K).astype(int)

    # AUROC on -rankpct (lower is better)
    # Use only rows with non-null best rank
    keep = out["proto_rankpct_best"].notna().to_numpy()
    out_keep = out.loc[keep].copy()
    x = (-out_keep["proto_rankpct_best"].to_numpy()).astype(float)
    yy = out_keep["y"].to_numpy().astype(int)

    responders = int((yy == 1).sum())
    nonresponders = int((yy == 0).sum())

    auc = float(roc_auc_score(yy, x))
    boot_mean, ci_lo, ci_hi = bootstrap_auc(x, yy, args.boot, rng)
    p_one, null_mean, null_std = permutation_p_one_sided(x, yy, auc, args.perm, rng)

    print("\nAUROC(-best_rank_percentile -> y)")
    print("--------------------------------")
    print(f"kept_for_auc={len(out_keep)} | responders={responders} | nonresponders={nonresponders}")
    print(f"AUROC = {auc:.6f}")
    print(f"Bootstrap: n={args.boot} mean={boot_mean:.6f} CI95=[{ci_lo:.6f}, {ci_hi:.6f}]")
    print(f"Permutation: n={args.perm} null_mean={null_mean:.6f} null_std={null_std:.6f} p_one_sided={p_one:.6g}")

    # Hit@K gaps (responders - nonresponders), with permutation p on gap
    gap_rows = []
    for K in Ks:
        hr = out_keep.loc[out_keep["y"] == 1, f"hit@{K}"].to_numpy().astype(int)
        hn = out_keep.loc[out_keep["y"] == 0, f"hit@{K}"].to_numpy().astype(int)
        gap = float(np.mean(hr) - np.mean(hn))
        p_gap = permutation_p_gap(hr, hn, args.perm, rng)
        gap_rows.append((K, float(np.mean(hr)), float(np.mean(hn)), gap, p_gap))

    print("\nHit@K (protocol-set) summary")
    print("----------------------------")
    for K, rrate, nrate, gap, p_gap in gap_rows:
        print(f"Hit@{K:4d}: resp={rrate:.4f} nonresp={nrate:.4f} gap={gap:.4f} perm_p(one-sided)={p_gap:.6g}")

    # Save outputs
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    out.to_csv(args.out_csv, index=False)
    print(f"\n[OK] wrote {args.out_csv}")

    summ = {
        "patients_total": n_total,
        "patients_mapped": n_mapped,
        "patients_unmapped": n_unmapped,
        "n_drugs_per_patient": n_drugs_per_patient,
        "obs_source": obs_source,
        "missing_proto_keys_used_identity": int(missing_proto_keys),
        "kept_for_auc": int(len(out_keep)),
        "responders": responders,
        "nonresponders": nonresponders,
        "auroc": auc,
        "boot_n": int(args.boot),
        "boot_mean": boot_mean,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "perm_n": int(args.perm),
        "null_mean": null_mean,
        "null_std": null_std,
        "p_one_sided": p_one,
    }
    # add hit@K numbers
    for K, rrate, nrate, gap, p_gap in gap_rows:
        summ[f"hit@{K}_resp"] = rrate
        summ[f"hit@{K}_nonresp"] = nrate
        summ[f"hit@{K}_gap"] = gap
        summ[f"hit@{K}_gap_perm_p"] = p_gap

    pd.DataFrame([summ]).to_csv(args.out_summary, index=False)
    print(f"[OK] wrote {args.out_summary}")


if __name__ == "__main__":
    main()
