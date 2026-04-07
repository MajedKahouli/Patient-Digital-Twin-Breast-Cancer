# scripts/02c_build_theta_p_patient_state.py
import argparse
from pathlib import Path

import pandas as pd


def _to_str(x):
    # safe string conversion for patient IDs
    if pd.isna(x):
        return None
    return str(x).strip()


def load_hallmark_patient_x_pathway(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)

    # Expected: rows=patients, cols=50 pathways
    # But handle if it's transposed
    if df.shape[1] > 200 and df.shape[0] <= 200:
        # likely pathway x patient, transpose
        df = df.T

    # Ensure patient_id is an index of strings
    if df.index.name is None:
        df.index.name = "patient_id"
    df.index = df.index.map(_to_str)

    # Pathway columns as strings
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    elif p.suffix in [".csv", ".tsv"]:
        sep = "\t" if p.suffix == ".tsv" else ","
        return pd.read_csv(p, sep=sep)
    else:
        raise ValueError(f"Unsupported input: {path}")


def standardize_patient_id(df: pd.DataFrame) -> pd.DataFrame:
    # Try common column names
    candidates = ["patient_id", "patient", "Patient", "ID", "sample_id", "subject_id"]
    pid_col = None
    for c in candidates:
        if c in df.columns:
            pid_col = c
            break

    if pid_col is None:
        # If already indexed by patient
        if df.index.name in ["patient_id", "patient"]:
            df = df.reset_index()
            pid_col = df.columns[0]
        else:
            raise ValueError(
                "Could not find a patient ID column. "
                "Expected one of: patient_id/patient/sample_id/subject_id or an index named patient_id."
            )

    df = df.copy()
    df["patient_id"] = df[pid_col].map(_to_str)
    if pid_col != "patient_id":
        df = df.drop(columns=[pid_col])
    return df


def main():
    ap = argparse.ArgumentParser(
        description="Build patient DT state Θ_p by merging Hallmark ssGSEA with patient/clinical tables."
    )
    ap.add_argument("--hallmark_px", required=True, help="hallmark_ssgsea_patient_x_pathway.parquet")
    ap.add_argument("--patients", required=True, help="patients.parquet (processed)")
    ap.add_argument("--clinical", required=False, default="", help="clinical_from_family.parquet (optional)")
    ap.add_argument("--out_theta", required=True, help="Output parquet for merged patient state Θ_p")
    ap.add_argument("--out_summary", required=False, default="", help="Optional CSV summary")

    args = ap.parse_args()

    print("[1/6] Loading Hallmark ssGSEA (patient x pathway)...")
    hallmark = load_hallmark_patient_x_pathway(args.hallmark_px)
    print("Hallmark shape:", hallmark.shape)
    print("Example patients:", list(hallmark.index[:5]))
    print("Example pathways:", list(hallmark.columns[:5]))

    print("[2/6] Loading patients table...")
    patients = standardize_patient_id(load_table(args.patients))
    print("Patients rows:", len(patients), "cols:", patients.shape[1])

    clinical = None
    if args.clinical:
        print("[3/6] Loading clinical table...")
        clinical = standardize_patient_id(load_table(args.clinical))
        print("Clinical rows:", len(clinical), "cols:", clinical.shape[1])
    else:
        print("[3/6] No clinical table provided (skipping).")

    print("[4/6] Merging tables...")
    # hallmark index -> column for merge
    hallmark_df = hallmark.reset_index().rename(columns={hallmark.index.name: "patient_id"})

    merged = hallmark_df.merge(patients, on="patient_id", how="left", validate="one_to_one")
    if clinical is not None:
        # allow some tables to have repeated patient_id; collapse by first non-null
        if clinical["patient_id"].duplicated().any():
            clinical = (
                clinical.sort_values("patient_id")
                .groupby("patient_id", as_index=False)
                .agg(lambda s: s.dropna().iloc[0] if s.dropna().shape[0] else None)
            )
        merged = merged.merge(clinical, on="patient_id", how="left")

    print("Merged rows:", len(merged), "cols:", merged.shape[1])

    print("[5/6] Final formatting: Θ_p matrix + metadata...")
    # Keep a clean index
    merged["patient_id"] = merged["patient_id"].map(_to_str)
    merged = merged.dropna(subset=["patient_id"]).drop_duplicates(subset=["patient_id"])
    merged = merged.set_index("patient_id")

    # Ensure pathway columns are numeric
    pathway_cols = [c for c in hallmark.columns if c in merged.columns]
    merged[pathway_cols] = merged[pathway_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Save
    out_theta = Path(args.out_theta)
    out_theta.parent.mkdir(parents=True, exist_ok=True)

    print("[6/6] Saving Θ_p patient state...")
    merged.to_parquet(out_theta)
    print("Saved:", str(out_theta))
    print("Final Θ_p+meta shape:", merged.shape)

    if args.out_summary:
        out_summary = Path(args.out_summary)
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        summary = pd.DataFrame(
            {
                "n_patients_total": [merged.shape[0]],
                "n_pathways": [len(pathway_cols)],
                "n_meta_cols": [merged.shape[1] - len(pathway_cols)],
                "pathways_example": [", ".join(pathway_cols[:5])],
            }
        )
        summary.to_csv(out_summary, index=False)
        print("Saved summary:", str(out_summary))


if __name__ == "__main__":
    main()
