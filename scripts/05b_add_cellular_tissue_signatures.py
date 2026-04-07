#!/usr/bin/env python3
"""
05b_add_cellular_tissue_signatures.py

Adds richer Cellular + Tissue / TME proxy features to a PDT theta table using bulk expression.

Inputs:
  --expr     gene x patient expression parquet (gene symbols as index)
  --theta_in patient x features parquet (existing theta)
Output:
  --out      patient x (features + new signatures) parquet

Notes:
- Works with your current file: expression_gene_x_patient_GENELEVEL_SYMBOLS.parquet
- Robust gene matching: uppercases, strips, handles "GENE|..." cases.
- Signature score = mean(z-scored expression) across genes in the signature.
"""

import argparse
import numpy as np
import pandas as pd


def clean_gene_symbol(g: str) -> str:
    g = str(g).strip()
    if g == "" or g.lower() == "nan":
        return ""
    # handle common multi-annotation formats
    if "|" in g:
        g = g.split("|")[0]
    if "///" in g:
        g = g.split("///")[0]
    return g.strip().upper()


def zscore_by_gene(expr: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score each gene across patients: (x - mean)/std
    """
    mu = expr.mean(axis=1)
    sd = expr.std(axis=1).replace(0, np.nan)
    z = expr.sub(mu, axis=0).div(sd, axis=0)
    return z


def score_signature(expr_z: pd.DataFrame, genes: list) -> pd.Series:
    """
    Score a signature for each patient as mean(z) over genes present.
    expr_z: gene x patient (z-scored)
    returns: patient-indexed Series
    """
    genes_present = [g for g in genes if g in expr_z.index]
    if len(genes_present) == 0:
        return pd.Series(index=expr_z.columns, data=np.nan)
    return expr_z.loc[genes_present].mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="Gene x patient expression parquet (gene symbols as index)")
    ap.add_argument("--theta_in", required=True, help="Patient x feature parquet")
    ap.add_argument("--out", required=True, help="Output parquet path")
    ap.add_argument("--min_genes", type=int, default=3, help="Minimum genes required to compute a signature")
    args = ap.parse_args()

    print("[1/6] Loading expression (gene x patient)...")
    expr = pd.read_parquet(args.expr)
    print(f"Expr shape: {expr.shape} (genes x patients)")
    print("Expr example genes:", list(expr.index[:5]))
    print("Expr example patients:", list(expr.columns[:5]))

    # Clean gene index
    print("[2/6] Cleaning gene symbols...")
    expr = expr.copy()
    expr.index = pd.Index([clean_gene_symbol(g) for g in expr.index])
    expr = expr[~expr.index.duplicated(keep="first")]
    expr = expr.loc[expr.index != ""]
    print("After cleaning, n genes:", expr.shape[0])

    # Ensure numeric
    expr = expr.apply(pd.to_numeric, errors="coerce")

    print("[3/6] Loading theta table...")
    theta = pd.read_parquet(args.theta_in)
    print(f"Theta shape: {theta.shape} (patients x features)")

    # Patient alignment (theta index should be patient_id)
    theta_patients = theta.index.astype(str)
    expr_patients = expr.columns.astype(str)

    common = theta_patients.intersection(expr_patients)
    print("[4/6] Aligning patients...")
    print("Patients in theta:", len(theta_patients))
    print("Patients in expr :", len(expr_patients))
    print("Common patients  :", len(common))
    if len(common) < 100:
        raise ValueError("Too few overlapping patients between theta and expression. Check patient IDs.")

    theta2 = theta.loc[common].copy()
    expr2 = expr.loc[:, common].copy()

    print("[5/6] Computing z-scored expression and signature scores...")
    expr_z = zscore_by_gene(expr2)

    # -----------------------------
    # Signature library (editable)
    # -----------------------------
    SIGS = {
        # Immune / lymphoid
        "SIG__CD8_TCELL": ["CD8A", "CD8B", "LCK", "TRAC", "TRBC1", "TRBC2", "GZMB", "PRF1"],
        "SIG__NK_CELL": ["NKG7", "KLRD1", "FCGR3A", "TRDC", "GNLY", "XCL1", "XCL2"],
        "SIG__B_CELL": ["MS4A1", "CD79A", "CD79B", "CD37", "BANK1", "CD74", "HLA-DRA"],
        "SIG__TREG": ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18"],

        # Cytotoxic / exhaustion / checkpoint
        "SIG__CYTOTOXICITY": ["GZMB", "PRF1", "NKG7", "GNLY", "GZMA", "IFNG"],
        "SIG__EXHAUSTION": ["PDCD1", "CTLA4", "LAG3", "TIGIT", "HAVCR2", "TOX"],
        "SIG__CHECKPOINT_PD1_PDL1": ["PDCD1", "CD274", "PDCD1LG2"],

        # Myeloid / macrophage
        "SIG__MYELOID": ["LYZ", "S100A8", "S100A9", "FCN1", "LGALS3", "LST1"],
        "SIG__MACROPHAGE": ["CD68", "CSF1R", "LST1", "C1QA", "C1QB", "C1QC"],
        "SIG__M2_MACROPHAGE_PROXY": ["MRC1", "CD163", "MSR1", "CCL18"],

        # Antigen presentation / IFN
        "SIG__MHC_I": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2"],
        "SIG__ANTIGEN_PRESENTATION": ["B2M", "TAP1", "TAP2", "PSMB8", "PSMB9", "HLA-A", "HLA-B", "HLA-C"],
        "SIG__IFN_RESPONSE": ["STAT1", "IRF1", "CXCL10", "CXCL9", "ISG15", "OAS1", "MX1"],

        # Stroma / ECM / TGFb stroma-like
        "SIG__STROMA_ECM": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "SPARC"],
        "SIG__FIBROBLAST": ["FAP", "PDGFRB", "PDGFRA", "COL1A1", "COL1A2", "ACTA2", "TAGLN"],
        "SIG__TGFb_STROMA": ["TGFB1", "TGFBR2", "SERPINE1", "CTGF", "COL1A1", "COL1A2"],

        # Composite “tissue logic”
        # inflamed: IFN + antigen presentation + cytotoxicity
        "SIG__INFLAMED_INDEX": ["IFNG", "CXCL9", "CXCL10", "STAT1", "B2M", "TAP1", "GZMB", "PRF1"],
        # excluded: high stroma/TGFb with low cytotoxic in many cases; we’ll keep it as pure stroma/tgfb proxy
        "SIG__EXCLUDED_STROMA_INDEX": ["TGFB1", "SERPINE1", "CTGF", "COL1A1", "COL1A2", "FN1", "SPARC"],
    }

    added = {}
    report_rows = []

    for name, genes in SIGS.items():
        genes_clean = [clean_gene_symbol(g) for g in genes]
        used = [g for g in genes_clean if g in expr_z.index]
        frac = len(used) / max(1, len(genes_clean))
        if len(used) < args.min_genes:
            s = pd.Series(index=expr_z.columns, data=np.nan)
            status = "SKIP_TOO_FEW_GENES"
        else:
            s = score_signature(expr_z, genes_clean)
            status = "OK"

        added[name] = s.values
        report_rows.append({
            "signature": name,
            "n_genes_total": len(genes_clean),
            "n_genes_used": len(used),
            "frac_used": frac,
            "status": status
        })
        print(f"  {name}: used {len(used)}/{len(genes_clean)} genes ({frac:.2f}) [{status}]")

    added_df = pd.DataFrame(added, index=expr_z.columns)
    # Fill NaNs if signature skipped? Better to keep NaN and let imputer handle later.
    out = theta2.join(added_df, how="left")

    # Optional: inflamed vs excluded scalar difference
    if "SIG__INFLAMED_INDEX" in out.columns and "SIG__EXCLUDED_STROMA_INDEX" in out.columns:
        out["SIG__INFLAMED_MINUS_EXCLUDED"] = out["SIG__INFLAMED_INDEX"] - out["SIG__EXCLUDED_STROMA_INDEX"]

    print("[6/6] Saving outputs...")
    out_path = args.out
    pd.DataFrame(report_rows).to_csv(
        str(pd.Path(out_path).with_suffix("").as_posix()) + "_signatures_report.csv"
        if hasattr(pd, "Path") else
        out_path.replace(".parquet", "_signatures_report.csv"),
        index=False
    )
    out.to_parquet(out_path)
    print("Saved:", out_path)
    print("Final shape:", out.shape)
    print("New signature cols added:", sum(c.startswith("SIG__") for c in out.columns))

if __name__ == "__main__":
    main()
