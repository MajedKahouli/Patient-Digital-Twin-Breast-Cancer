# scripts/20_validation_topk_enrichment.py
# Top-k enrichment validation:
#   Does the observed drug for a patient appear in the DT's top-k ranked drugs
#   more often for responders than non-responders?
#
# Inputs:
#   - patients parquet (pdt_primary_987.parquet)
#   - dt scores parquet (patient_drug_scores.parquet) from script 17
#   - lincs drug delta table (for available drug names)
#
# Output:
#   - validation_topk_table.csv (per-patient ranks, hit@k, percentiles)
#   - validation_topk_summary.txt (stats summary)

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd

try:
    from scipy.stats import mannwhitneyu, fisher_exact
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False


def normalize_name(x: str) -> str:
    x = str(x).lower().strip()
    x = re.sub(r"[_-]+", " ", x)
    x = re.sub(r"\s+", " ", x)
    return x


# You can extend this safely over time
ALIASES = {
    "paclitaxel": ["paclitaxel", "taxol"],
    "neratinib": ["neratinib", "hki-272", "hki 272"],
    "ganetespib": ["ganetespib", "sta-9090", "sta 9090"],
    "mk 2206": ["mk-2206", "mk2206", "mk 2206"],

    # these are biologics / often absent in LINCS:
    "amg 386": ["trebananib", "amg 386"],
    "pertuzumab": ["pertuzumab"],
    "ganitumab": ["ganitumab"],
    "carboplatin": ["carboplatin"],
}


def infer_observed_drug_from_patients(dfp: pd.DataFrame) -> pd.Series:
    drug_cols = [c for c in dfp.columns if c.startswith("DRUG__")]
    if drug_cols:
        M = dfp[drug_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
        idx = M.argmax(axis=1)
        mx = M.max(axis=1)
        obs = []
        for k, j in enumerate(idx):
            if mx[k] > 0:
                obs.append(drug_cols[int(j)].replace("DRUG__", ""))
            else:
                obs.append(None)
        return pd.Series(obs, index=dfp.index, name="observed_drug_raw")
    # fallback
    if "arm" in dfp.columns:
        return dfp["arm"].astype(str).rename("observed_drug_raw")
    raise ValueError("No DRUG__ columns and no 'arm' column found to infer observed drug.")


def map_to_lincs_name(observed_raw: str, avail_norm: set) -> tuple[str, int]:
    """
    Returns (mapped_name_norm or None, mapped_flag)
    mapped_flag = 1 if mapped, else 0
    """
    if observed_raw is None or str(observed_raw).strip() == "" or str(observed_raw).lower() == "none":
        return None, 0

    key = normalize_name(observed_raw)
    cands = [key] + [normalize_name(a) for a in ALIASES.get(key, [])]

    for c in cands:
        if c in avail_norm:
            return c, 1
    return None, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", default="data/processed/frozen/pdt_primary_987.parquet")
    ap.add_argument("--scores", default="data/processed/dt_sim/patient_drug_scores.parquet")
    ap.add_argument("--lincs", default="data/processed/lincs/lincs_delta_theta_hallmark_by_drug_ALL24h_minsigs20.parquet")
    ap.add_argument("--label-col", default="pcr_binary")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--outdir", default="data/processed/dt_sim")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dfp = pd.read_parquet(args.patients)
    dfs = pd.read_parquet(args.scores)
    dfl = pd.read_parquet(args.lincs)

    if args.label_col not in dfp.columns:
        raise ValueError(f"Missing label col {args.label_col} in patients table")

    # observed drug
    obs_raw = infer_observed_drug_from_patients(dfp)

    # LINCS available names (normalized)
    lincs_norm = dfl["drug"].astype(str).map(normalize_name)
    avail_norm = set(lincs_norm.tolist())

    # map each patient observed drug -> lincs normalized name (or None)
    mapped_name = []
    mapped_flag = []
    for x in obs_raw.tolist():
        mname, mflag = map_to_lincs_name(x, avail_norm)
        mapped_name.append(mname)
        mapped_flag.append(mflag)

    mapped_name = pd.Series(mapped_name, index=dfp.index, name="observed_drug_mapped_norm")
    mapped_flag = pd.Series(mapped_flag, index=dfp.index, name="mapped")

    # Prepare scores: normalize drug names to same normalization
    dfs = dfs.copy()
    dfs["patient_id"] = dfs["patient_id"].astype(str)
    dfs["drug_norm"] = dfs["drug"].astype(str).map(normalize_name)

    # Create per-patient rank table for the observed drug
    # Efficient approach:
    #  - compute rank per patient by sorting score desc
    #  - pull the rank of observed drug_norm
    topk = args.topk
    y = dfp[args.label_col].astype(int).to_numpy()

    # Sort by (patient_id, score desc) and compute rank
    dfs = dfs.sort_values(["patient_id", "pcr_score"], ascending=[True, False])
    dfs["rank"] = dfs.groupby("patient_id").cumcount() + 1  # 1..n_drugs
    n_drugs = int(dfs.groupby("patient_id").size().iloc[0])  # should be 3738

    # Build lookup: (patient_id, drug_norm) -> rank, score
    # Use merge instead of dict for memory safety
    patients_idx = np.arange(len(dfp))
    patient_id_series = pd.Series([str(i) for i in patients_idx], index=dfp.index, name="patient_id")

    obs_df = pd.DataFrame({
        "row_index": patients_idx,
        "patient_id": patient_id_series.values,
        "y": y,
        "observed_drug_raw": obs_raw.astype(str).values,
        "observed_drug_mapped_norm": mapped_name.astype(str).values,
        "mapped": mapped_flag.values,
    })

    obs_df_m = obs_df[obs_df["mapped"] == 1].copy()
    # Merge to get rank and score for observed drug
    merged = obs_df_m.merge(
        dfs[["patient_id", "drug_norm", "rank", "pcr_score"]],
        left_on=["patient_id", "observed_drug_mapped_norm"],
        right_on=["patient_id", "drug_norm"],
        how="left",
    )

    merged["hit_topk"] = (merged["rank"] <= topk).astype(int)
    merged["rank_percentile"] = 1.0 - (merged["rank"] - 1) / float(n_drugs - 1)

    out_table = outdir / f"validation_topk_table_top{topk}.csv"
    merged.to_csv(out_table, index=False)

    # Summary stats
    mapped_n = int(len(merged))
    resp_n = int((merged["y"] == 1).sum())
    non_n = int((merged["y"] == 0).sum())

    hit_rate_all = float(merged["hit_topk"].mean())
    hit_rate_resp = float(merged.loc[merged["y"] == 1, "hit_topk"].mean()) if resp_n > 0 else float("nan")
    hit_rate_non = float(merged.loc[merged["y"] == 0, "hit_topk"].mean()) if non_n > 0 else float("nan")

    med_pct_resp = float(merged.loc[merged["y"] == 1, "rank_percentile"].median()) if resp_n > 0 else float("nan")
    med_pct_non = float(merged.loc[merged["y"] == 0, "rank_percentile"].median()) if non_n > 0 else float("nan")

    # Fisher exact on hit_topk
    fisher_p = None
    mw_p = None
    if HAVE_SCIPY and resp_n > 0 and non_n > 0:
        a = int(((merged["y"] == 1) & (merged["hit_topk"] == 1)).sum())
        b = int(((merged["y"] == 1) & (merged["hit_topk"] == 0)).sum())
        c = int(((merged["y"] == 0) & (merged["hit_topk"] == 1)).sum())
        d = int(((merged["y"] == 0) & (merged["hit_topk"] == 0)).sum())
        _, fisher_p = fisher_exact([[a, b], [c, d]], alternative="greater")

        resp_pct = merged.loc[merged["y"] == 1, "rank_percentile"].to_numpy()
        non_pct = merged.loc[merged["y"] == 0, "rank_percentile"].to_numpy()
        _, mw_p = mannwhitneyu(resp_pct, non_pct, alternative="greater")

    # Permutation test for Hit@k gap
    rng = np.random.default_rng(13)
    obs_gap = hit_rate_resp - hit_rate_non
    perm_p = None
    if args.n_perm > 0 and resp_n > 0 and non_n > 0:
        y_vec = merged["y"].to_numpy().copy()
        hit_vec = merged["hit_topk"].to_numpy()
        null = []
        for _ in range(args.n_perm):
            rng.shuffle(y_vec)
            hr = hit_vec[y_vec == 1].mean()
            hn = hit_vec[y_vec == 0].mean()
            null.append(hr - hn)
        null = np.asarray(null)
        perm_p = float((null >= obs_gap).mean())

    # Print + write summary
    summary = []
    summary.append("Top-k Enrichment Validation")
    summary.append("====================================")
    summary.append(f"patients_total={len(dfp)}")
    summary.append(f"patients_mapped={mapped_n}")
    summary.append(f"responders={resp_n} nonresponders={non_n}")
    summary.append(f"n_drugs_per_patient={n_drugs}")
    summary.append("")
    summary.append(f"Hit@{topk} (all) = {hit_rate_all:.4f}")
    summary.append(f"Hit@{topk} (responders) = {hit_rate_resp:.4f}")
    summary.append(f"Hit@{topk} (nonresponders) = {hit_rate_non:.4f}")
    summary.append(f"Hit@{topk} gap (resp-non) = {obs_gap:.4f}")
    summary.append("")
    summary.append(f"Median rank_percentile responders = {med_pct_resp:.4f}")
    summary.append(f"Median rank_percentile nonresponders = {med_pct_non:.4f}")
    summary.append("")
    summary.append("Stats:")
    summary.append(f"fisher_exact_p(one-sided, greater) = {fisher_p if fisher_p is not None else 'NA (scipy missing?)'}")
    summary.append(f"mannwhitneyu_p(one-sided, greater) = {mw_p if mw_p is not None else 'NA (scipy missing?)'}")
    summary.append(f"permutation_p(one-sided, hit@k gap) = {perm_p if perm_p is not None else 'NA'}")
    summary.append("")
    summary.append(f"[OK] wrote {out_table}")

    out_sum = outdir / f"validation_topk_summary_top{topk}.txt"
    out_sum.write_text("\n".join(summary), encoding="utf-8")

    print("\n".join(summary))


if __name__ == "__main__":
    main()
