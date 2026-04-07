# scripts/16_validation_observed_rank_auc.py
# Validate whether responders tend to have better (lower) observed-drug rank percentile.
# Computes AUROC(y ~ -rank_percentile) + bootstrap CI + permutation p-value
# Also reports per-observed-drug AUROC (and weighted mean).

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def safe_auc(y: np.ndarray, s: np.ndarray):
    """Return AUROC or np.nan if not computable (single-class)."""
    y = np.asarray(y)
    s = np.asarray(s)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))

def bootstrap_auc(y, s, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        auc = safe_auc(y[idx], s[idx])
        if np.isfinite(auc):
            vals.append(auc)
    vals = np.array(vals, dtype=float)
    if len(vals) == 0:
        return np.nan, (np.nan, np.nan), vals
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(np.mean(vals)), (float(lo), float(hi)), vals

def permutation_pvalue(y, s, n_perm=2000, seed=0, one_sided=True):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    obs = safe_auc(y, s)
    null = []
    for _ in range(n_perm):
        y_perm = rng.permutation(y)
        auc = safe_auc(y_perm, s)
        if np.isfinite(auc):
            null.append(auc)
    null = np.array(null, dtype=float)
    if len(null) == 0 or not np.isfinite(obs):
        return obs, np.nan, np.nan, np.nan, null
    null_mean = float(null.mean())
    null_std = float(null.std(ddof=1)) if len(null) > 1 else 0.0
    if one_sided:
        # p = P(null >= observed)
        p = float((null >= obs).mean())
    else:
        # two-sided around 0.5 could also be used, but default is one-sided "greater"
        p = float((np.abs(null - 0.5) >= np.abs(obs - 0.5)).mean())
    return obs, null_mean, null_std, p, null

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True, help="CSV with columns incl. y and rank_percentile (e.g., obs_rank_distribution_stable_enriched.csv)")
    ap.add_argument("--y-col", default="y", help="Binary label col (1=resp,0=nonresp)")
    ap.add_argument("--rankpct-col", default="obs_rank_percentile", help="Observed-drug rank percentile col (lower is better)")
    ap.add_argument("--drug-col", default="obs_mapped", help="Observed drug name col for per-drug breakdown (fallbacks handled)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-per-drug", type=int, default=20, help="Minimum n to report per-drug AUROC")
    ap.add_argument("--out-dir", default="data/processed/dt_sim")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    # Flexible fallbacks (because your column names varied across scripts)
    if args.y_col not in df.columns:
        for c in ["y", "label", "pcr_binary", "outcome", "response"]:
            if c in df.columns:
                args.y_col = c
                break
    if args.rankpct_col not in df.columns:
        for c in ["obs_rank_percentile", "rank_percentile"]:
            if c in df.columns:
                args.rankpct_col = c
                break
    if args.drug_col not in df.columns:
        for c in ["obs_mapped", "observed_drug_mapped", "observed_drug", "obs_raw", "obs_raw_norm", "drug"]:
            if c in df.columns:
                args.drug_col = c
                break

    missing = [c for c in [args.y_col, args.rankpct_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {df.columns.tolist()}")

    # Keep only rows with rank_percentile available
    d = df[[args.y_col, args.rankpct_col] + ([args.drug_col] if args.drug_col in df.columns else [])].copy()
    d = d.dropna(subset=[args.y_col, args.rankpct_col])

    # Ensure numeric
    d[args.y_col] = pd.to_numeric(d[args.y_col], errors="coerce")
    d[args.rankpct_col] = pd.to_numeric(d[args.rankpct_col], errors="coerce")
    d = d.dropna(subset=[args.y_col, args.rankpct_col])

    y = d[args.y_col].astype(int).to_numpy()
    # We want higher score = better predicted response, but lower rank_percentile is better,
    # so use negative percentile as the "score" for AUROC.
    s = (-d[args.rankpct_col]).to_numpy(dtype=float)

    n = len(y)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())

    print("Observed-drug rank-percentile AUROC")
    print("=================================")
    print(f"n={n} | responders={n1} | nonresponders={n0}")
    obs_auc = safe_auc(y, s)
    print(f"AUROC(-{args.rankpct_col} -> {args.y_col}) = {obs_auc:.6f}")

    boot_mean, (ci_lo, ci_hi), boot_vals = bootstrap_auc(y, s, n_boot=args.boot, seed=args.seed)
    print(f"Bootstrap: n={len(boot_vals)} mean={boot_mean:.6f} CI95=[{ci_lo:.6f}, {ci_hi:.6f}]")

    obs_auc2, null_mean, null_std, p_one, null_vals = permutation_pvalue(
        y, s, n_perm=args.perm, seed=args.seed + 1, one_sided=True
    )
    print(f"Permutation: n={len(null_vals)} null_mean={null_mean:.6f} null_std={null_std:.6f} p_one_sided={p_one:.6g}")

    # Per-drug breakdown
    per_drug_rows = []
    if args.drug_col in d.columns:
        g = d.groupby(args.drug_col, dropna=False)
        for drug, sub in g:
            yy = sub[args.y_col].astype(int).to_numpy()
            ss = (-sub[args.rankpct_col]).to_numpy(dtype=float)
            nn = len(sub)
            nn1 = int((yy == 1).sum())
            if nn >= args.min_per_drug and len(np.unique(yy)) == 2:
                auc = safe_auc(yy, ss)
                per_drug_rows.append({"drug": str(drug), "n": nn, "n_resp": nn1, "auroc": auc})
        per_drug = pd.DataFrame(per_drug_rows).sort_values(["n"], ascending=False) if per_drug_rows else pd.DataFrame()

        if len(per_drug) > 0:
            w_auc = float(np.average(per_drug["auroc"].to_numpy(), weights=per_drug["n"].to_numpy()))
            print("\nPer-observed-drug AUROC (filtered by min n)")
            print("------------------------------------------")
            print(per_drug.to_string(index=False))
            print(f"\nWeighted mean AUROC (by n): {w_auc:.6f}")
        else:
            print("\nPer-observed-drug AUROC: not enough data (or no drug column).")

    # Save outputs
    os.makedirs(args.out_dir, exist_ok=True)
    out_summary = os.path.join(args.out_dir, "validation16_rank_auc_summary.csv")
    summary = pd.DataFrame([{
        "n": n, "responders": n1, "nonresponders": n0,
        "auroc": obs_auc,
        "boot_n": len(boot_vals), "boot_mean": boot_mean, "ci95_lo": ci_lo, "ci95_hi": ci_hi,
        "perm_n": len(null_vals), "null_mean": null_mean, "null_std": null_std, "p_one_sided": p_one
    }])
    summary.to_csv(out_summary, index=False)
    print(f"\n[OK] wrote {out_summary}")

    if args.drug_col in d.columns and len(per_drug_rows) > 0:
        out_per_drug = os.path.join(args.out_dir, "validation16_rank_auc_per_drug.csv")
        per_drug.to_csv(out_per_drug, index=False)
        print(f"[OK] wrote {out_per_drug}")

if __name__ == "__main__":
    main()
