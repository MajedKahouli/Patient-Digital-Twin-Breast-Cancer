# scripts/19_validate_observed_drug_counterfactual.py
# Counterfactual validation:
# For each patient, compare DT score for the OBSERVED drug vs random drugs.
#
# Outputs:
#  - data/processed/dt_sim/obs_vs_random_per_patient.csv
#  - data/processed/dt_sim/obs_vs_random_summary.txt

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd


def normalize_name(x: str) -> str:
    x = str(x).lower().strip()
    x = re.sub(r"[_-]+", " ", x)
    x = re.sub(r"\s+", " ", x)
    return x


def infer_observed_drug_from_patients(dfp: pd.DataFrame, arm_col: str = "arm") -> pd.Series:
    drug_cols = [c for c in dfp.columns if c.startswith("DRUG__")]
    if drug_cols:
        M = dfp[drug_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
        idx = M.argmax(axis=1)
        mx = M.max(axis=1)
        obs = [drug_cols[int(i)].replace("DRUG__", "") if mx[k] > 0 else None for k, i in enumerate(idx)]
        return pd.Series(obs, index=dfp.index, name="observed_drug")
    if arm_col in dfp.columns:
        return dfp[arm_col].astype(str).rename("observed_drug")
    raise ValueError("Could not infer observed drug: no DRUG__ columns and no arm column.")


def build_lincs_name_maps(dfl: pd.DataFrame):
    # We map normalized name -> canonical LINCS name (first occurrence)
    canonical = dfl["drug"].astype(str).tolist()
    normed = [normalize_name(x) for x in canonical]
    norm_to_canon = {}
    for c, n in zip(canonical, normed):
        if n not in norm_to_canon:
            norm_to_canon[n] = c
    return set(norm_to_canon.keys()), norm_to_canon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", default="data/processed/frozen/pdt_primary_987.parquet")
    ap.add_argument("--scores", default="data/processed/dt_sim/patient_drug_scores.parquet")
    ap.add_argument("--lincs", default="data/processed/lincs/lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet")
    ap.add_argument("--outdir", default="data/processed/dt_sim")

    ap.add_argument("--score-col", default="pcr_score", help="Column to use from scores parquet.")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--n-random", type=int, default=200, help="How many random drugs per patient to sample.")
    ap.add_argument("--seed", type=int, default=13)

    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    print("[INFO] Loading patients:", args.patients)
    dfp = pd.read_parquet(args.patients)

    print("[INFO] Loading LINCS drug table:", args.lincs)
    dfl = pd.read_parquet(args.lincs)
    avail_norm, norm_to_canon = build_lincs_name_maps(dfl)

    print("[INFO] Loading scores:", args.scores)
    dfs = pd.read_parquet(args.scores)

    # ensure patient_id is str for consistent filtering
    if "patient_id" not in dfs.columns:
        raise ValueError("Scores file must contain 'patient_id'.")
    dfs["patient_id"] = dfs["patient_id"].astype(str)

    if args.score_col not in dfs.columns:
        raise ValueError(f"Scores file missing score column '{args.score_col}'. Available: {list(dfs.columns)}")

    # infer patient_id
    if "patient_id" in dfp.columns:
        patient_ids = dfp["patient_id"].astype(str)
    else:
        # fallback to row index like script 17
        patient_ids = pd.Series([str(i) for i in range(len(dfp))], index=dfp.index, name="patient_id")

    obs_raw = infer_observed_drug_from_patients(dfp)
    obs_norm = obs_raw.map(normalize_name)

    # Optional aliases (ONLY for hard cases). Keep small + explicit.
    # NOTE: Biologics often won't exist in LINCS (e.g., pertuzumab, ganitumab).
    ALIASES = {
        "amg 386": ["trebananib", "amg 386"],
        "mk 2206": ["mk-2206", "mk2206", "mk 2206"],
        "paclitaxel": ["paclitaxel", "taxol"],
        "neratinib": ["neratinib", "hki-272", "hki 272"],
        "ganetespib": ["ganetespib", "sta-9090", "sta 9090"],
        "carboplatin": ["carboplatin"],
        "pertuzumab": ["pertuzumab"],
        "ganitumab": ["ganitumab"],
    }

    def resolve_to_lincs_canonical(x_norm: str):
        # exact normalized match
        if x_norm in avail_norm:
            return norm_to_canon[x_norm]
        # alias tries
        for a in ALIASES.get(x_norm, []):
            a_norm = normalize_name(a)
            if a_norm in avail_norm:
                return norm_to_canon[a_norm]
        return None

    obs_lincs = obs_norm.map(resolve_to_lincs_canonical)

    # Build a patient table for join
    meta = pd.DataFrame({
        "patient_id": patient_ids.values,
        "observed_drug_raw": obs_raw.astype(str).values,
        "observed_drug_norm": obs_norm.astype(str).values,
        "observed_drug_lincs": obs_lincs.astype(object).values,
    })

    # Mapping stats
    mapped_mask = meta["observed_drug_lincs"].notna()
    print(f"[INFO] Patients total: {len(meta)}")
    print(f"[INFO] Observed drug mapped to LINCS: {int(mapped_mask.sum())}/{len(meta)} ({100.0*mapped_mask.mean():.1f}%)")

    unmapped = meta.loc[~mapped_mask, "observed_drug_raw"].value_counts()
    if len(unmapped) > 0:
        print("[INFO] Top unmapped observed drugs:")
        print(unmapped.head(20).to_string())

    # Merge scores with observed drug per patient
    # We'll compute per patient:
    # - s_obs
    # - win_rate over random samples
    # - obs percentile (1=best)
    # - obs in topK
    keep = meta[mapped_mask].copy()
    # small optimization: keep only mapped patients in scores
    dfs_m = dfs.merge(keep[["patient_id", "observed_drug_lincs"]], on="patient_id", how="inner")

    # Prepare per-patient loop (987 patients, each has ~3738 rows)
    out_rows = []
    topk = int(args.topk)
    n_random = int(args.n_random)

    print("[INFO] Running observed-vs-random validation...")
    grp = dfs_m.groupby("patient_id", sort=False)

    for pid, g in grp:
        # g has columns: patient_id, drug, score_col, observed_drug_lincs
        obs_drug = g["observed_drug_lincs"].iloc[0]
        scores = g[args.score_col].to_numpy()
        drugs = g["drug"].astype(str).to_numpy()

        # find observed index
        # (should be exactly one row)
        obs_idx = np.where(drugs == obs_drug)[0]
        if len(obs_idx) == 0:
            # should not happen if mapping is consistent, but be safe
            continue
        obs_idx = int(obs_idx[0])
        s_obs = float(scores[obs_idx])

        # percentile rank (1.0 means best/top)
        # rank among all drugs (descending)
        # percentile = fraction of drugs with score <= s_obs
        # We'll use descending rank: best has rank 1
        # percentile_best = 1 - (rank-1)/(n-1)
        n = len(scores)
        # compute rank without sorting full array via counting
        rank = int(np.sum(scores > s_obs) + 1)  # 1..n
        percentile_best = 1.0 - (rank - 1) / max(1, (n - 1))

        # topK hit
        # topK means rank <= topK
        in_topk = int(rank <= topk)

        # random sampling excluding observed
        if n <= 1:
            continue
        # sample indices from [0..n-1] excluding obs_idx
        # create candidate indices once
        cand = np.arange(n)
        cand = cand[cand != obs_idx]
        k = min(n_random, len(cand))
        rand_idx = rng.choice(cand, size=k, replace=False)
        s_rand = scores[rand_idx]
        win_rate = float(np.mean(s_obs > s_rand))
        mean_gap = float(s_obs - float(np.mean(s_rand)))

        out_rows.append({
            "patient_id": pid,
            "observed_drug": obs_drug,
            "s_obs": s_obs,
            "win_rate_vs_random": win_rate,
            "mean_gap_vs_random": mean_gap,
            "rank": rank,
            "percentile_best": percentile_best,
            f"in_top{topk}": in_topk,
            "n_drugs": n,
            "n_random": k,
        })

    out_df = pd.DataFrame(out_rows)
    out_path = outdir / "obs_vs_random_per_patient.csv"
    out_df.to_csv(out_path, index=False)
    print("[OK] Wrote per-patient results:", out_path)

    # Summary
    summary_path = outdir / "obs_vs_random_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Observed-vs-Random Counterfactual Validation\n")
        f.write("===========================================\n\n")
        f.write(f"patients_total = {len(meta)}\n")
        f.write(f"patients_mapped = {int(mapped_mask.sum())}\n")
        f.write(f"patients_unmapped = {int((~mapped_mask).sum())}\n")
        f.write(f"topk = {topk}\n")
        f.write(f"n_random = {n_random}\n\n")

        if len(out_df) > 0:
            f.write("Key metrics (over mapped patients)\n")
            f.write("--------------------------------\n")
            f.write(f"mean_win_rate = {out_df['win_rate_vs_random'].mean():.4f}\n")
            f.write(f"median_win_rate = {out_df['win_rate_vs_random'].median():.4f}\n")
            f.write(f"mean_percentile_best = {out_df['percentile_best'].mean():.4f}\n")
            f.write(f"median_percentile_best = {out_df['percentile_best'].median():.4f}\n")
            f.write(f"topk_hit_rate = {out_df[f'in_top{topk}'].mean():.4f}\n")
            f.write("\nDistribution (win_rate quantiles)\n")
            f.write(str(out_df["win_rate_vs_random"].quantile([0.1,0.25,0.5,0.75,0.9]).to_string()))
            f.write("\n")

        if len(unmapped) > 0:
            f.write("\nTop unmapped observed drugs\n")
            f.write("--------------------------\n")
            f.write(unmapped.head(50).to_string())
            f.write("\n")

    print("[OK] Wrote summary:", summary_path)
    print("[DONE]")


if __name__ == "__main__":
    main()
