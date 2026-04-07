#!/usr/bin/env python
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import gseapy as gp


def load_gmt_genes(gmt_path: str) -> set[str]:
    genes = set()
    with open(gmt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                for g in parts[2:]:
                    g = g.strip()
                    if g:
                        genes.add(g.upper())
    return genes


def extract_res_dataframe(res) -> pd.DataFrame:
    """Return the main result dataframe from gseapy result object."""
    for attr in ["res2d", "results", "resultsOnSamples"]:
        if hasattr(res, attr):
            df = getattr(res, attr)
            if isinstance(df, pd.DataFrame) and len(df) > 0:
                return df.copy()
    raise RuntimeError("Could not find result DataFrame on the gseapy ssGSEA result object.")


def to_score_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert gseapy ssGSEA output to a score matrix with:
      rows = pathways (gene sets)
      cols = samples (patients)
      values = ES scores

    gseapy sometimes returns:
      A) long/tidy: columns include Name, Term, ES (rows = sample-pathway pairs)
      B) matrix already: rows=pathways, cols=samples (numeric)
    """
    cols = set(map(str, df.columns))

    # Case A: tidy/long format
    if {"Name", "Term", "ES"}.issubset(cols):
        # keep only required columns
        core = df[["Name", "Term", "ES"]].copy()
        core["Name"] = core["Name"].astype(str)
        core["Term"] = core["Term"].astype(str)
        core["ES"] = pd.to_numeric(core["ES"], errors="coerce")

        mat = core.pivot(index="Term", columns="Name", values="ES")
        mat.index.name = "pathway"
        mat.columns.name = "patient_id"
        return mat

    # Case B: already matrix-like — keep only numeric columns
    # Coerce to numeric and drop all-nan columns
    numeric = df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all").dropna(axis=0, how="all")

    # Ensure names are strings
    numeric.index = numeric.index.astype(str)
    numeric.columns = numeric.columns.astype(str)
    numeric.index.name = "pathway"
    numeric.columns.name = "patient_id"
    return numeric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="Gene x patient expression parquet (index=gene symbol)")
    ap.add_argument("--gmt", required=True, help="Hallmark GMT file path")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--max_size", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading expression...")
    expr = pd.read_parquet(args.expr)
    expr.index = expr.index.astype(str)

    print("[2/4] Filtering genes to those in GMT (speeds up and avoids mismatch)...")
    gmt_genes = load_gmt_genes(args.gmt)

    expr_uc = expr.copy()
    expr_uc.index = expr_uc.index.str.upper()
    keep = expr_uc.index.isin(gmt_genes)

    print(f"Kept {int(keep.sum())}/{expr_uc.shape[0]} genes present in GMT.")
    if keep.sum() < 2000:
        print("WARNING: Fewer than 2000 genes overlap GMT. Check gene symbols formatting if unexpected.")

    expr_uc = expr_uc.loc[keep]

    print("[3/4] Running ssGSEA (Hallmark)...")
    res = gp.ssgsea(
        data=expr_uc,                 # genes x samples
        gene_sets=args.gmt,
        sample_norm_method="rank",
        min_size=args.min_size,
        max_size=args.max_size,
        outdir=None,
        permutation_num=0,
        no_plot=True,
        threads=args.threads,         # processes deprecated
    )

    raw_res = extract_res_dataframe(res)
    score_mat = to_score_matrix(raw_res)          # pathways x patients

    # Final cleaning for parquet
    score_mat = score_mat.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    score_mat = score_mat.dropna(axis=0, how="all").dropna(axis=1, how="all")

    patient_x_pathway = score_mat.T
    patient_x_pathway.index = patient_x_pathway.index.astype(str)
    patient_x_pathway.columns = patient_x_pathway.columns.astype(str)
    patient_x_pathway.index.name = "patient_id"

    print("[4/4] Saving outputs...")
    out_pq_px = out_dir / "hallmark_ssgsea_patient_x_pathway.parquet"
    out_pq_xp = out_dir / "hallmark_ssgsea_pathway_x_patient.parquet"
    patient_x_pathway.to_parquet(out_pq_px)
    score_mat.to_parquet(out_pq_xp)

    print(f"Saved: {out_pq_px}")
    print(f"Saved: {out_pq_xp}")
    print("Patient x Pathway shape:", patient_x_pathway.shape)
    print("Pathway x Patient shape:", score_mat.shape)
    print("Example pathways:", list(score_mat.index[:5]))
    print("Example patients:", list(score_mat.columns[:5]))


if __name__ == "__main__":
    main()
