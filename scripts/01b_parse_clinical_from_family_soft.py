# scripts/01b_parse_clinical_from_family_soft.py
import argparse
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_binary(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    mapping = {
        "1": 1, "0": 0,
        "yes": 1, "no": 0,
        "true": 1, "false": 0,
        "pcr": 1, "non-pcr": 0, "nonpcr": 0,
        "complete response": 1,
        "pathologic complete response": 1,
        "pathological complete response": 1,
    }
    if s in mapping:
        return mapping[s]
    m = re.search(r"([01])$", s)
    if m:
        return int(m.group(1))
    return np.nan


def parse_family_soft(family_soft_gz: Path) -> pd.DataFrame:
    """
    Parse GEO family SOFT file by SAMPLE blocks.
    Extracts GSM and key clinical fields from !Sample_characteristics_ch1 lines:
      - patient id (ResID)
      - arm
      - pcr
      - hr / her2 / mp
    """

    # Map of our output fields -> possible key aliases appearing before ":" in characteristics lines.
    # IMPORTANT: in GSE196096, ResID appears as "patient id: <number>"
    key_map = {
        "arm": ["arm", "treatment", "treatment arm", "therapy arm"],
        "pcr": ["pcr", "pathologic complete response", "pathological complete response"],
        "hr": ["hr", "hormone receptor", "er/pr", "estrogen receptor"],
        "her2": ["her2", "her2 status"],
        "mp": ["mp", "molecular profile", "molecular subtype", "pam50"],
        "resid": ["patient id", "patient_id", "resid", "res id", "ispy", "i-spy", "i-spy2", "ispy2", "subject id", "subject"],
    }

    records = []
    current = None

    # SOFT line patterns
    gsm_re = re.compile(r"^\^sample\s*=\s*(GSM\d+)", re.IGNORECASE)
    title_re = re.compile(r"^!sample_title\s*=\s*(.+)$", re.IGNORECASE)
    platform_re = re.compile(r"^!sample_platform_id\s*=\s*(GPL\d+)", re.IGNORECASE)
    char_re = re.compile(r"^!sample_characteristics_ch1\s*=\s*(.+)$", re.IGNORECASE)

    def match_field(line_value: str):
        """
        line_value looks like: 'patient id: 100899' or 'arm: Paclitaxel + ...'
        We do substring matching on the key part to be robust to naming variation.
        """
        if ":" not in line_value:
            return None, None
        k, v = line_value.split(":", 1)
        k = k.strip().lower()
        v = v.strip()

        # substring matching
        for out_key, aliases in key_map.items():
            for a in aliases:
                a = a.lower()
                if a in k:
                    return out_key, v

        # fallbacks for id-like keys
        if "patient" in k and "id" in k:
            return "resid", v
        if "res" in k and "id" in k:
            return "resid", v

        return None, None

    with gzip.open(family_soft_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n")

            m = gsm_re.match(line)
            if m:
                if current is not None:
                    records.append(current)
                current = {"sample_id": m.group(1)}
                continue

            if current is None:
                continue

            m = title_re.match(line)
            if m:
                current["title"] = m.group(1).strip()
                continue

            m = platform_re.match(line)
            if m:
                current["platform_id"] = m.group(1).strip()
                continue

            m = char_re.match(line)
            if m:
                kv = m.group(1).strip()
                field, val = match_field(kv)
                if field:
                    # keep first non-empty
                    if field not in current or pd.isna(current.get(field)) or str(current.get(field)).strip() == "":
                        current[field] = val
                else:
                    current.setdefault("characteristics_raw", []).append(kv)

    if current is not None:
        records.append(current)

    df = pd.DataFrame(records)

    # Patient identifier: prefer resid (patient id) if found, else GSM
    if "resid" in df.columns:
        df["patient_id"] = df["resid"].fillna(df["sample_id"]).astype(str)
    else:
        df["patient_id"] = df["sample_id"].astype(str)

    # Normalize pCR
    if "pcr" in df.columns:
        df["pcr_binary"] = df["pcr"].apply(normalize_binary)
    else:
        df["pcr_binary"] = np.nan

    # Join raw characteristics if any
    if "characteristics_raw" in df.columns:
        df["characteristics_raw"] = df["characteristics_raw"].apply(
            lambda x: "; ".join(x) if isinstance(x, list) else x
        )

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family_soft", required=True, type=Path, help="GSE196096_family.soft.gz")
    ap.add_argument("--out", required=True, type=Path, help="Output parquet path")
    args = ap.parse_args()

    df = parse_family_soft(args.family_soft)

    keep = [
        "sample_id", "patient_id",
        "arm", "pcr", "pcr_binary",
        "hr", "her2", "mp",
        "platform_id", "title",
        "characteristics_raw",
    ]
    keep = [c for c in keep if c in df.columns]
    df = df[keep].drop_duplicates(subset=["sample_id"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    print("Saved:", args.out)
    print("Rows:", len(df))
    preview_cols = [c for c in ["sample_id", "patient_id", "arm", "pcr_binary"] if c in df.columns]
    print(df[preview_cols].head())


if __name__ == "__main__":
    main()
