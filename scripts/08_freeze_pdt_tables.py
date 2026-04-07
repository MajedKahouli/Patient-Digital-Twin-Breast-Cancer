# scripts/08_freeze_pdt_tables.py
import argparse
import json
from pathlib import Path
import pandas as pd


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _manifest_for(df: pd.DataFrame, name: str) -> dict:
    return {
        "name": name,
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default="data/processed/dt_train_table.parquet")
    ap.add_argument("--secondary", default="data/processed/dt_train_table_with_rppa.parquet")
    ap.add_argument("--outdir", default="data/processed/frozen")
    ap.add_argument("--id-col", default="patient_id")
    ap.add_argument("--label-col", default="pcr_binary")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    manifest = {"frozen_tables": [], "checks": {}}

    # Freeze primary
    primary_in = Path(args.primary)
    dfp = pd.read_parquet(primary_in)
    assert args.label_col in dfp.columns, f"Missing label column: {args.label_col}"
    if args.id_col in dfp.columns:
        # enforce unique ids if present
        dup = dfp[args.id_col].duplicated().sum()
        if dup > 0:
            raise ValueError(f"Primary has {dup} duplicated {args.id_col} rows.")
    primary_out = outdir / "pdt_primary_987.parquet"
    _ensure_parent(primary_out)
    dfp.to_parquet(primary_out, index=False)
    manifest["frozen_tables"].append(_manifest_for(dfp, "primary_987"))

    # Freeze secondary (optional)
    secondary_in = Path(args.secondary)
    if secondary_in.exists():
        dfs = pd.read_parquet(secondary_in)
        assert args.label_col in dfs.columns, f"Missing label column: {args.label_col}"
        if args.id_col in dfs.columns:
            dup = dfs[args.id_col].duplicated().sum()
            if dup > 0:
                raise ValueError(f"Secondary has {dup} duplicated {args.id_col} rows.")
        secondary_out = outdir / "pdt_secondary_736_rppa.parquet"
        _ensure_parent(secondary_out)
        dfs.to_parquet(secondary_out, index=False)
        manifest["frozen_tables"].append(_manifest_for(dfs, "secondary_736_rppa"))
        manifest["checks"]["secondary_exists"] = True
    else:
        manifest["checks"]["secondary_exists"] = False

    # Write manifest
    manifest_path = outdir / "freeze_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[OK] Frozen tables written to: {outdir}")
    print(f"[OK] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
