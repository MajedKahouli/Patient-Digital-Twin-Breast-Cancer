# scripts/15_lincs_parse_siginfo.py
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--siginfo", default="data/raw/LINCS/siginfo_beta.txt")
    ap.add_argument("--out", default="data/processed/lincs/siginfo_beta.parquet")
    args = ap.parse_args()

    siginfo_path = Path(args.siginfo)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(siginfo_path, sep="\t", low_memory=False)

    # Keep anything useful if present (won’t error if missing)
    keep = [c for c in [
        "sig_id",
        "pert_id", "pert_iname", "cmap_name",
        "pert_type",
        "cell_id",
        "pert_dose", "pert_dose_unit",
        "pert_time", "pert_time_unit",
        "distil_cc_q75", "distil_ss",
        "is_touchstone",
    ] if c in df.columns]

    df = df[keep].copy()

    df.to_parquet(out_path, index=False)
    print(f"[OK] Wrote siginfo parquet: {out_path}")
    print(f"[INFO] Rows: {len(df):,} | Cols: {df.shape[1]}")
    print("[INFO] Columns:", list(df.columns))
    print(df.head(3))


if __name__ == "__main__":
    main()
