#!/usr/bin/env python
from __future__ import annotations

import argparse
import gzip
import re
from pathlib import Path

import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_gz", required=True, help="GSE194040 ... geneLevel ... .txt.gz")
    ap.add_argument("--out", required=True, help="Output parquet path")
    return ap.parse_args()


def clean_patient_id(x: str) -> str:
    """
    Columns contain IDs like:
      629606-GPL20078
    We keep the leading digits only.
    """
    s = str(x).strip().strip('"').strip("'")
    m = re.match(r"^(\d+)", s)
    return m.group(1) if m else s


def is_numeric_token(s: str) -> bool:
    return bool(re.fullmatch(r"\d+(\.\d+)?", s))


def header_line_is_patient_ids(tokens: list[str]) -> bool:
    # must be many tokens and first ~10 should look like patient IDs (digits / digits-GPLxxxx)
    if len(tokens) < 10:
        return False
    ok = 0
    for t in tokens[:10]:
        if re.fullmatch(r"\d+", t) or re.fullmatch(r"\d+-GPL\d+", t):
            ok += 1
    return ok >= 9


def data_line_starts_with_gene(tokens: list[str]) -> bool:
    # gene symbol typically has letters (FAM174B etc.)
    if not tokens:
        return False
    return any(ch.isalpha() for ch in tokens[0])


def find_header_and_first_data_line(gz_path: str) -> tuple[list[str], list[str], int]:
    """
    Returns:
      header_tokens, first_data_tokens, header_line_index
    """
    header_tokens = None
    first_data_tokens = None
    header_i = None

    with gzip.open(gz_path, "rt", errors="ignore") as f:
        for i, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            toks = re.split(r"\s+", s)
            # find header line (patient ids)
            if header_tokens is None and header_line_is_patient_ids(toks):
                header_tokens = toks
                header_i = i
                continue
            # first data line after header
            if header_tokens is not None:
                first_data_tokens = toks
                break

    if header_tokens is None or first_data_tokens is None or header_i is None:
        raise RuntimeError("Could not detect header + first data line. Paste the first ~20 lines of the file.")

    return header_tokens, first_data_tokens, header_i


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[1/7] Inspecting file header + first data line...")
    header_tokens, first_data_tokens, header_i = find_header_and_first_data_line(args.in_gz)
    print(f"Detected header line index (0-based): {header_i}")
    print(f"Header first 5 tokens: {header_tokens[:5]}")
    print(f"First data first 5 tokens: {first_data_tokens[:5]}")

    # This is the expected structure for your file:
    # header: 756412 111881 451816 ...
    # data : FAM174B 10.481 11.212 ...
    if not data_line_starts_with_gene(first_data_tokens):
        raise RuntimeError(
            "First data row does NOT start with a gene-like symbol. "
            "Your file might not be gene-symbol-first. Paste the first two non-empty lines."
        )

    # Build explicit column names:
    # column0 = gene
    # columns1.. = patient IDs from header line
    colnames = ["gene"] + header_tokens

    print("[2/7] Reading matrix with explicit columns (robust whitespace)...")
    df = pd.read_csv(
        args.in_gz,
        compression="gzip",
        sep=r"\s+",
        engine="python",
        header=None,           # IMPORTANT: we will supply colnames ourselves
        names=colnames,
        skiprows=header_i + 1  # skip through the header line
    )
    print(f"Raw shape (after skipping header): {df.shape}")
    print(f"Columns first 5: {list(df.columns[:5])}")
    print(f"First row preview: gene={df.iloc[0,0]}  first_expr={df.iloc[0,1]}")

    print("[3/7] Setting gene symbols as index...")
    df["gene"] = df["gene"].astype(str).str.strip()
    df = df[df["gene"].notna() & (df["gene"] != "") & (df["gene"].str.lower() != "nan")]
    df = df.set_index("gene")

    print("[4/7] Cleaning patient IDs (columns) + collapsing duplicates...")
    df.columns = [clean_patient_id(c) for c in df.columns]
    if df.columns.duplicated().any():
        extra = len(df.columns) - df.columns.nunique()
        print(f"Found duplicate patient IDs after cleaning: {extra} duplicate columns (collapsing by mean).")
        df = df.T.groupby(level=0).mean().T
    print(f"Shape after patient collapse: {df.shape}")

    print("[5/7] Numeric conversion...")
    df = df.apply(pd.to_numeric, errors="coerce")

    print("[6/7] Collapsing duplicate genes (if any)...")
    if df.index.duplicated().any():
        extra = len(df.index) - df.index.nunique()
        print(f"Duplicate gene symbols detected: {extra} duplicate rows (collapsing by mean).")
        df = df.groupby(level=0).mean()

    print("[7/7] Saving parquet...")
    df.to_parquet(out_path)
    print(f"Saved: {out_path}")
    print(f"Final shape: {df.shape}")
    print(f"First 10 genes: {list(df.index[:10])}")
    print(f"First 10 patients: {list(df.columns[:10])}")


if __name__ == "__main__":
    main()
