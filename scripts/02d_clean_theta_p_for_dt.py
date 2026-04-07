import argparse
from pathlib import Path
import pandas as pd


def coalesce(df, primary, fallback):
    """Use primary column, fall back to secondary when missing."""
    out = df[primary].copy()
    mask = out.isna()
    out.loc[mask] = df.loc[mask, fallback]
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Clean Θ_p patient state into DT-ready format"
    )
    ap.add_argument("--in_theta", required=True,
                    help="theta_p_patient_state.parquet")
    ap.add_argument("--out", required=True,
                    help="theta_p_dt_ready.parquet")

    args = ap.parse_args()

    print("[1/5] Loading Θ_p patient state...")
    df = pd.read_parquet(args.in_theta)
    print("Input shape:", df.shape)

    print("[2/5] Identifying pathway columns (Θ_p)...")
    pathway_cols = [c for c in df.columns if c.startswith("HALLMARK_")]
    print("Number of pathway features:", len(pathway_cols))

    print("[3/5] Cleaning and standardizing metadata...")
    clean = pd.DataFrame(index=df.index)
    clean.index.name = "patient_id"

    clean["arm"] = coalesce(df, "arm_y", "arm_x")
    clean["pcr_binary"] = coalesce(df, "pcr_binary_y", "pcr_binary_x")
    clean["hr"] = df["hr_y"]
    clean["her2"] = df["her2_y"]
    clean["mp"] = df["mp_y"]
    clean["platform_id"] = df["platform_id_y"]
    clean["characteristics_raw"] = df["characteristics_raw_y"]

    print("Non-null pCR:", clean["pcr_binary"].notna().sum())

    print("[4/5] Attaching Θ_p cellular state...")
    final = pd.concat([clean, df[pathway_cols]], axis=1)

    print("[5/5] Saving DT-ready patient state...")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    final.to_parquet(out)

    print("Saved:", out)
    print("Final shape:", final.shape)
    print("Columns:", list(final.columns[:10]), "...")

if __name__ == "__main__":
    main()
