# scripts/17_validation_paper_ready_table.py
# Paper-ready summary table for Validation 1+2 (Observed-drug rank AUROC + Protocol-set enrichment)
# Outputs:
#  - data/processed/dt_sim/validation17_paper_table.csv
#  - data/processed/dt_sim/validation17_paper_table.md
#
# Usage (PowerShell):
# python -W ignore::FutureWarning scripts/17_validation_paper_ready_table.py `
#   --obs-csv data/processed/dt_sim/obs_rank_distribution_stable_enriched.csv `
#   --protocolset-summary data/processed/dt_sim/validation16_protocolset_summary.csv `
#   --out-prefix data/processed/dt_sim/validation17 `
#   --boot 2000 --perm 2000 --seed 0 `
#   --Ks 50,100,200,500

import argparse
import os
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

try:
    from scipy.stats import mannwhitneyu
except Exception:
    mannwhitneyu = None


def cliff_delta(x, y):
    """
    Cliff's delta effect size for two independent samples.
    delta = P(X>Y) - P(X<Y), ranges [-1, 1].
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    gt = 0
    lt = 0
    for xi in x:
        gt += np.sum(xi > y)
        lt += np.sum(xi < y)
    return (gt - lt) / (len(x) * len(y))


def bootstrap_auc(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)
    idx = np.arange(len(y))
    aucs = []
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        yb = y[b]
        sb = s[b]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, sb))
    aucs = np.asarray(aucs, dtype=float)
    if len(aucs) == 0:
        return np.nan, (np.nan, np.nan)
    lo, hi = np.quantile(aucs, [0.025, 0.975])
    return float(np.mean(aucs)), (float(lo), float(hi))


def permutation_p_one_sided(y, s, observed_auc, n=2000, seed=0):
    """
    One-sided p-value: P(null_auc >= observed_auc)
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)

    null = np.empty(n, dtype=float)
    for i in range(n):
        yp = rng.permutation(y)
        null[i] = roc_auc_score(yp, s)

    p = (np.sum(null >= observed_auc) + 1) / (n + 1)
    return float(p), float(np.mean(null)), float(np.std(null))


def parse_Ks(s):
    if s is None or str(s).strip() == "":
        return [50, 100, 200, 500]
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def safe_mwu(x, y, alternative="two-sided"):
    if mannwhitneyu is None:
        return np.nan
    try:
        res = mannwhitneyu(x, y, alternative=alternative)
        return float(res.pvalue)
    except Exception:
        return np.nan


def _escape_md(text):
    if text is None:
        return ""
    s = str(text)
    # escape pipes and newlines
    s = s.replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    return s


def df_to_markdown_no_tabulate(df: pd.DataFrame) -> str:
    """
    Minimal markdown table writer (no dependency on tabulate).
    """
    cols = list(df.columns)
    # convert to strings + escape
    data = [[_escape_md(v) for v in row] for row in df.itertuples(index=False, name=None)]
    header = "| " + " | ".join([_escape_md(c) for c in cols]) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(r) + " |" for r in data]
    return "\n".join([header, sep] + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-csv", required=True, help="obs_rank_distribution_*_enriched.csv")
    ap.add_argument("--y-col", default="y")
    ap.add_argument("--rankpct-col", default="obs_rank_percentile")
    ap.add_argument("--drug-col", default="obs_mapped")  # your file has 'obs_mapped'
    ap.add_argument("--protocolset-summary", default=None, help="validation16_protocolset_summary.csv (optional)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--Ks", default="50,100,200,500")
    ap.add_argument("--out-prefix", default="data/processed/dt_sim/validation17")
    args = ap.parse_args()

    Ks = parse_Ks(args.Ks)
    obs = pd.read_csv(args.obs_csv)

    if args.y_col not in obs.columns:
        raise ValueError(f"Missing y column '{args.y_col}'. Available: {obs.columns.tolist()}")

    if args.rankpct_col not in obs.columns:
        fallbacks = ["obs_rank_percentile", "rank_percentile", "rankpct"]
        found = None
        for c in fallbacks:
            if c in obs.columns:
                found = c
                break
        if found is None:
            raise ValueError(f"Missing rank-percentile column. Tried {fallbacks}. Available: {obs.columns.tolist()}")
        args.rankpct_col = found

    if args.drug_col not in obs.columns:
        fallbacks = ["obs_mapped", "observed_drug_mapped", "observed_drug_norm", "obs_raw"]
        found = None
        for c in fallbacks:
            if c in obs.columns:
                found = c
                break
        if found is None:
            raise ValueError(f"Missing drug column. Tried {fallbacks}. Available: {obs.columns.tolist()}")
        args.drug_col = found

    df = obs.copy()
    df = df.dropna(subset=[args.rankpct_col, args.y_col]).copy()

    # AUROC uses a "score" where higher => more likely responder.
    # Smaller rank percentile is better, so use negative.
    y = df[args.y_col].astype(int).to_numpy()
    s = (-df[args.rankpct_col].astype(float)).to_numpy()

    auc = float(roc_auc_score(y, s))
    boot_mean, (ci_lo, ci_hi) = bootstrap_auc(y, s, n=args.boot, seed=args.seed)
    p_one, null_mean, null_std = permutation_p_one_sided(y, s, auc, n=args.perm, seed=args.seed)

    r_rankpct = df.loc[df[args.y_col] == 1, args.rankpct_col].astype(float).to_numpy()
    nr_rankpct = df.loc[df[args.y_col] == 0, args.rankpct_col].astype(float).to_numpy()

    p_mwu = safe_mwu(r_rankpct, nr_rankpct, alternative="less")
    cd = cliff_delta(-r_rankpct, -nr_rankpct)

    # Per-drug AUROC
    per = []
    for drug, g in df.groupby(args.drug_col):
        yy = g[args.y_col].astype(int).to_numpy()
        if len(np.unique(yy)) < 2:
            continue
        ss = (-g[args.rankpct_col].astype(float)).to_numpy()
        per.append({
            "drug": str(drug),
            "n": int(len(g)),
            "n_resp": int(np.sum(yy == 1)),
            "auroc": float(roc_auc_score(yy, ss)),
        })
    per_df = pd.DataFrame(per).sort_values(["n"], ascending=False)

    w_auc = float(np.average(per_df["auroc"], weights=per_df["n"])) if len(per_df) else np.nan

    # Hit@K from columns if present, otherwise compute from obs_rank/rank if available
    hit_rows = []
    for K in Ks:
        col = f"hit@{K}"
        if col not in df.columns:
            if "obs_rank" in df.columns:
                df[col] = (df["obs_rank"].astype(float) <= K).astype(int)
            elif "rank" in df.columns:
                df[col] = (df["rank"].astype(float) <= K).astype(int)
            else:
                df[col] = np.nan

        resp = df.loc[df[args.y_col] == 1, col].astype(float)
        non = df.loc[df[args.y_col] == 0, col].astype(float)
        if resp.notna().sum() == 0 or non.notna().sum() == 0:
            hit_rows.append({"K": K, "hit_resp": np.nan, "hit_nonresp": np.nan, "gap": np.nan})
        else:
            hr = float(resp.mean())
            hn = float(non.mean())
            hit_rows.append({"K": K, "hit_resp": hr, "hit_nonresp": hn, "gap": hr - hn})

    hit_df = pd.DataFrame(hit_rows)

    # Optional protocol-set summary
    proto = None
    if args.protocolset_summary and os.path.exists(args.protocolset_summary):
        proto = pd.read_csv(args.protocolset_summary)

    rows = []
    rows.append({
        "Section": "Observed-drug rank AUROC",
        "Metric": "AUROC(-rank_percentile → responder)",
        "Value": f"{auc:.6f}",
        "CI95": f"[{ci_lo:.6f}, {ci_hi:.6f}]",
        "Permutation_p(one-sided)": f"{p_one:.6g}",
        "Notes": f"n={len(df)} (resp={int(np.sum(y==1))}, nonresp={int(np.sum(y==0))}); null_mean={null_mean:.6f}±{null_std:.6f}",
    })
    rows.append({
        "Section": "Observed-drug rank AUROC",
        "Metric": "Mann–Whitney U p (responders rankpct < nonresp)",
        "Value": f"{p_mwu:.6g}" if np.isfinite(p_mwu) else "NA",
        "CI95": "",
        "Permutation_p(one-sided)": "",
        "Notes": "Uses rank_percentile (lower is better).",
    })
    rows.append({
        "Section": "Observed-drug rank AUROC",
        "Metric": "Cliff’s delta (on -rank_percentile)",
        "Value": f"{cd:.6f}" if np.isfinite(cd) else "NA",
        "CI95": "",
        "Permutation_p(one-sided)": "",
        "Notes": "Positive => responders tend to have better (lower) ranks.",
    })
    rows.append({
        "Section": "Observed-drug rank AUROC",
        "Metric": "Weighted mean AUROC (per-observed drug, by n)",
        "Value": f"{w_auc:.6f}" if np.isfinite(w_auc) else "NA",
        "CI95": "",
        "Permutation_p(one-sided)": "",
        "Notes": "Weighted by sample size per observed drug.",
    })

    for _, r in hit_df.iterrows():
        K = int(r["K"])
        if np.isfinite(r["hit_resp"]):
            val = f"resp={r['hit_resp']:.4f}, nonresp={r['hit_nonresp']:.4f}, gap={r['gap']:.4f}"
        else:
            val = "NA"
        rows.append({
            "Section": "Observed-drug hits",
            "Metric": f"Hit@{K} (observed drug in top-K)",
            "Value": val,
            "CI95": "",
            "Permutation_p(one-sided)": "",
            "Notes": "Computed from obs_rank/rank if available.",
        })

    if proto is not None and len(proto) > 0:
        def get1(col):
            return proto[col].iloc[0] if col in proto.columns else np.nan

        proto_auc = get1("auroc")
        proto_lo = get1("ci95_lo")
        proto_hi = get1("ci95_hi")
        proto_p = get1("p_one_sided") if "p_one_sided" in proto.columns else get1("perm_p_one_sided")

        rows.append({
            "Section": "Protocol-set enrichment",
            "Metric": "AUROC(-best_rank_percentile → responder)",
            "Value": f"{proto_auc:.6f}" if np.isfinite(proto_auc) else "NA",
            "CI95": f"[{proto_lo:.6f}, {proto_hi:.6f}]" if np.isfinite(proto_lo) and np.isfinite(proto_hi) else "",
            "Permutation_p(one-sided)": f"{proto_p:.6g}" if np.isfinite(proto_p) else "",
            "Notes": "From validation16_protocolset_summary.csv",
        })

    out_table = pd.DataFrame(rows)

    out_csv = args.out_prefix + "_paper_table.csv"
    out_md = args.out_prefix + "_paper_table.md"
    out_perdrug_csv = args.out_prefix + "_per_drug_auroc.csv"

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    out_table.to_csv(out_csv, index=False)

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Validation Summary (Paper-ready)\n\n")
        f.write(df_to_markdown_no_tabulate(out_table))
        f.write("\n\n## Per-observed-drug AUROC\n\n")
        if len(per_df) == 0:
            f.write("_No per-drug AUROC computed (insufficient class variation per drug)._")
        else:
            f.write(df_to_markdown_no_tabulate(per_df))
        f.write("\n")

    per_df.to_csv(out_perdrug_csv, index=False)

    print("================================================")
    print("[OK] wrote", out_csv)
    print("[OK] wrote", out_md)
    print("[OK] wrote", out_perdrug_csv)
    print("================================================")
    print("Overall AUROC(-rankpct->y):", auc)
    print("CI95:", (ci_lo, ci_hi), "| perm p(one-sided):", p_one)
    if len(per_df) > 0:
        print("Per-drug weighted AUROC:", w_auc)
    else:
        print("Per-drug weighted AUROC: NA (no per-drug rows)")
    print("Hit@K (observed drug):")
    print(hit_df.to_string(index=False))


if __name__ == "__main__":
    main()
