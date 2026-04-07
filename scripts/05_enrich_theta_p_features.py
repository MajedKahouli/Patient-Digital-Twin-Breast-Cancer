#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
05_enrich_theta_p_features.py

Goal
----
Enrich the DT-ready patient state (Theta_p) with extra biologically-meaningful
features computed directly from the gene expression matrix (gene symbols).

Inputs
------
--expr      data/processed/expression_gene_x_patient_GENELEVEL_SYMBOLS.parquet
            (rows=genes, cols=patient IDs as strings)

--theta_dt  data/processed/theta_p_dt_ready.parquet
            (rows=patient IDs, has metadata + 50 HALLMARK_* scores)

Outputs
-------
--out       data/processed/theta_p_dt_enriched.parquet
            (patient rows; includes previous theta_dt columns + new features)

Notes
-----
- Uses simple "mean z-score" signature scoring per patient:
  For each signature gene list:
    1) take expression for genes present
    2) z-score each gene across patients
    3) score per patient = mean(zscores of genes)
- Also adds a few single-gene features if present (e.g., ESR1, ERBB2, MKI67).
- Safe with missing genes: computes with the genes that are found.
"""

import argparse
import re
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# -----------------------------
# Signature definitions (edit freely)
# -----------------------------
SIGNATURES: Dict[str, List[str]] = {
    # proliferation / cell cycle
    "SIG__PROLIFERATION": ["MKI67", "TOP2A", "AURKA", "AURKB", "BIRC5", "CCNB1", "CCNB2", "CDC20", "CDK1", "MCM2", "MCM4", "MCM6", "TYMS"],
    # estrogen receptor program (very rough proxy)
    "SIG__ER_PROGRAM": ["ESR1", "PGR", "GATA3", "TFF1", "FOXA1", "XBP1", "BCL2"],
    # HER2 program (rough proxy)
    "SIG__HER2_PROGRAM": ["ERBB2", "GRB7", "FGFR4"],
    # immune cytotoxicity / T cell activity (proxy)
    "SIG__CYTOTOXIC_TCELL": ["CD8A", "CD8B", "GZMB", "PRF1", "NKG7", "GNLY"],
    # interferon response (proxy)
    "SIG__IFNG_AXIS": ["IFNG", "CXCL9", "CXCL10", "STAT1", "IRF1"],
    # epithelial-mesenchymal transition proxy
    "SIG__EMT_PROXY": ["VIM", "SNAI1", "SNAI2", "ZEB1", "ZEB2", "TWIST1"],
    # epithelial marker proxy
    "SIG__EPITHELIAL_PROXY": ["EPCAM", "KRT8", "KRT18", "KRT19"],
}

# Individual genes we also want as direct features (if present)
SINGLE_GENE_FEATURES: List[str] = ["ESR1", "PGR", "ERBB2", "MKI67", "PDCD1", "CD274"]  # PD-1 / PD-L1 included as examples


# -----------------------------
# Helpers
# -----------------------------
def normalize_gene_symbol(s: str) -> str:
    """Make gene symbols consistent: uppercase, strip whitespace."""
    if s is None:
        return ""
    s = str(s).strip()
    # If there are multiple symbols separated by delimiters, keep the first token.
    # (You can change this if needed.)
    s = re.split(r"[|/;,\s]+", s)[0]
    return s.upper()


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score each row (gene) across columns (patients).
    Returns float32 for memory friendliness.
    """
    x = df.to_numpy(dtype=np.float64, copy=True)
    mu = np.nanmean(x, axis=1, keepdims=True)
    sd = np.nanstd(x, axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    z = (x - mu) / sd
    return pd.DataFrame(z.astype(np.float32), index=df.index, columns=df.columns)


def score_signature(expr_gene_x_patient: pd.DataFrame, genes: List[str]) -> Tuple[pd.Series, int]:
    """
    Compute mean-z score signature per patient.
    Returns (scores, n_genes_used).
    """
    genes_norm = [normalize_gene_symbol(g) for g in genes]
    genes_norm = [g for g in genes_norm if g]  # remove empties

    present = [g for g in genes_norm if g in expr_gene_x_patient.index]
    if len(present) == 0:
        scores = pd.Series(np.nan, index=expr_gene_x_patient.columns, name="score")
        return scores, 0

    sub = expr_gene_x_patient.loc[present]
    z = zscore_rows(sub)
    scores = z.mean(axis=0)
    scores.name = "score"
    return scores, len(present)


def load_expr(expr_path: str) -> pd.DataFrame:
    """
    Load gene x patient matrix where index is gene symbols.
    Ensures:
    - index normalized to uppercase gene symbols
    - columns are strings (patient IDs)
    - values are numeric float32
    """
    df = pd.read_parquet(expr_path)

    # Normalize gene symbols
    new_index = df.index.map(normalize_gene_symbol)
    df.index = new_index

    # Drop empty gene symbols
    df = df[df.index != ""]

    # If duplicates after normalization, collapse by mean
    if df.index.duplicated().any():
        df = df.groupby(df.index).mean()

    # Ensure patient IDs are strings
    df.columns = df.columns.map(lambda x: str(x).strip())

    # Convert to numeric
    df = df.apply(pd.to_numeric, errors="coerce").astype(np.float32)

    return df


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="Parquet: gene x patient with gene symbols as index")
    ap.add_argument("--theta_dt", required=True, help="Parquet: DT-ready Theta_p (patients x features)")
    ap.add_argument("--out", required=True, help="Parquet output: enriched DT-ready table")
    args = ap.parse_args()

    print("[1/6] Loading expression (gene x patient)...")
    expr = load_expr(args.expr)
    print(f"Expr shape: {expr.shape} (genes x patients)")
    print(f"Expr example genes: {list(expr.index[:5])}")
    print(f"Expr example patients: {list(expr.columns[:5])}")

    print("[2/6] Loading DT-ready theta table...")
    theta = pd.read_parquet(args.theta_dt)
    print(f"Theta_dt shape: {theta.shape} (patients x features)")
    # Assume patient_id is the index (your pipeline does that). If not, try to fix.
    if theta.index.name is None or theta.index.name == "":
        # still fine; we just treat index as patient IDs
        pass
    theta.index = theta.index.map(lambda x: str(x).strip())

    print("[3/6] Aligning patient IDs between theta and expr...")
    common = theta.index.intersection(expr.columns)
    print(f"Patients in theta: {theta.shape[0]}")
    print(f"Patients in expr : {expr.shape[1]}")
    print(f"Common patients  : {len(common)}")

    if len(common) < 50:
        raise RuntimeError(
            "Too few overlapping patient IDs between theta_dt index and expr columns. "
            "Check that expr columns are patient IDs and theta_dt index is patient_id."
        )

    # Subset both to common patients
    theta2 = theta.loc[common].copy()
    expr2 = expr[common].copy()

    print("[4/6] Computing signature scores...")
    new_feats = {}

    # Signature scores
    for name, genes in SIGNATURES.items():
        scores, used = score_signature(expr2, genes)
        print(f"  {name}: used {used}/{len(genes)} genes")
        new_feats[name] = scores.astype(np.float32)

    # Single gene features (z-scored across patients so they behave like other features)
    print("[5/6] Adding single-gene features (z-scored)...")
    for g in SINGLE_GENE_FEATURES:
        gn = normalize_gene_symbol(g)
        colname = f"GENE__{gn}"
        if gn in expr2.index:
            vec = expr2.loc[gn].astype(np.float32)
            # z-score across patients
            v = vec.to_numpy(dtype=np.float64)
            mu = np.nanmean(v)
            sd = np.nanstd(v)
            if sd == 0:
                sd = 1.0
            z = ((v - mu) / sd).astype(np.float32)
            new_feats[colname] = pd.Series(z, index=expr2.columns, name=colname)
            print(f"  {colname}: OK")
        else:
            print(f"  {colname}: missing (gene not found)")

    feats_df = pd.DataFrame(new_feats, index=common)

    # Merge
    enriched = theta2.join(feats_df, how="left")

    # Minor hygiene: replace +/-inf with nan
    enriched = enriched.replace([np.inf, -np.inf], np.nan)

    print("[6/6] Saving enriched DT-ready table...")
    enriched.to_parquet(args.out)
    print(f"Saved: {args.out}")
    print(f"Final shape: {enriched.shape}")
    added = feats_df.shape[1]
    print(f"Added features: {added}")
    print("New feature examples:", list(feats_df.columns[:10]))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        raise
