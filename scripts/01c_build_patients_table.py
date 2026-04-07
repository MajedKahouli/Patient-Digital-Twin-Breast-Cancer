import argparse
from pathlib import Path
import pandas as pd


def clean_id(x):
    return str(x).strip().strip('"').strip("'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, type=Path)
    ap.add_argument("--clinical", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    expr = pd.read_parquet(args.expr)
    clinical = pd.read_parquet(args.clinical)

    # Clean expression column IDs (these are ResIDs)
    expr_cols_clean = pd.Index([clean_id(c) for c in expr.columns], name="patient_id")

    # Clean clinical patient_id
    clinical = clinical.copy()
    clinical["patient_id_clean"] = clinical["patient_id"].apply(clean_id)

    clinical_by_patient = clinical.set_index("patient_id_clean")

    overlap = expr_cols_clean.isin(clinical_by_patient.index).sum()
    print(f"Overlap expr ↔ clinical patient_id: {overlap} / {len(expr_cols_clean)}")

    if overlap == 0:
        print("Example expr IDs:", expr_cols_clean[:10].tolist())
        print("Example clinical patient_id:", clinical_by_patient.index[:10].tolist())
        raise ValueError("No overlap between expression columns and clinical patient_id.")

    # Keep only patients with labels
    keep_ids = expr_cols_clean[expr_cols_clean.isin(clinical_by_patient.index)]

    # Subset expression and relabel columns to patient_id
    expr2 = expr.loc[:, keep_ids.tolist()].copy()
    expr2.columns = keep_ids.tolist()

   # Build patients table in same order (avoid index/column collision)
    patients = clinical_by_patient.loc[keep_ids].copy()
    patients = patients.reset_index(drop=True)
    patients["patient_id"] = list(keep_ids)

    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    patients.to_parquet(args.out, index=False)
    expr2.to_parquet(out_dir / "expression_gene_x_patient_labeled.parquet")

    print("Saved:", args.out)
    print("Saved:", out_dir / "expression_gene_x_patient_labeled.parquet")
    print(patients[["patient_id", "arm", "pcr_binary"]].head())
    print(patients["pcr_binary"].value_counts(dropna=False).head())



if __name__ == "__main__":
    main()
