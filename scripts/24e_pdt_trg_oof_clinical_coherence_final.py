#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
24e_pdt_trg_oof_clinical_coherence_final.py

Publication-oriented clinical-coherence validation for the original PDT
transition-reversal gate (TRG) ablation, using ONLY the strict outer-fold OOF
full-library scores produced by the strict PDT-TRG 24D run.

Primary scientific question
---------------------------
Does the correctly aligned original PDT transition-reversal gate produce
more clinically coherent OOF drug rankings than:
    1) a patient-shuffled gate,
    2) a population-average gate, and
    3) no gate?

Endpoints
---------
A) Exact observed-drug recovery
   - observed_drug_raw from the frozen I-SPY2 patient table
   - tie-aware rank among all 3,738 LINCS drugs
   - Hit@K for K = 10, 25, 50, 100, 200, 500
   - responder/non-responder Hit@K and gap
   - one-sided patient-label permutation p-value for the gap
   - one-sided Fisher exact test
   - responder vs non-responder rank-percentile Mann-Whitney test

B) Compact administered protocol-set recovery
   - active DRUG__* columns in the frozen patient table
   - best tie-aware rank among mapped LINCS drugs in the patient's protocol
   - Hit@K for K = 10, 25, 50, 100, 200, 500
   - responder/non-responder Hit@K and gap
   - one-sided patient-label permutation p-value for the gap
   - AUROC using protocol coherence score = 1 - rank_percentile
   - patient-level bootstrap 95% CI
   - one-sided label-permutation p-value for AUROC

C) Direct Real-vs-control tests
   - difference in responder/non-responder Hit@K enrichment gap
     (Real gap - Control gap), tested by paired patient-label permutation
   - difference in protocol AUROC (Real - Control), tested with the same
     permuted labels for both variants

Tie handling
------------
This is critical for the matched PDT-TRG controls. Average-gate and no-gate may
collapse to identical scores across the full drug library for a patient.
Sorting exact ties by file/drug order would manufacture arbitrary Top-K hits.

Therefore:
    PRIMARY rank = average/mid-rank among exact score ties.
    CONSERVATIVE rank = worst rank among exact score ties (saved as diagnostic).

Hit@K and rank-percentile statistics use the primary tie-aware mid-rank.
Real/shuffled rankings are generally unique, so this choice mainly protects
the collapsed controls from artificial ordering.

Inputs
------
results/gating/drug_aware_utility/24_final_gate_ablation/
  24d_oof_full_library_strict/
    real_gate_oof_full_library_scores.parquet
    shuffled_gate_oof_full_library_scores.parquet
    average_gate_oof_full_library_scores.parquet
    no_gate_oof_full_library_scores.parquet
    fold_assignments.csv

data/processed/frozen/pdt_primary_987_with_obsdrug.parquet

Output
------
results/gating/drug_aware_utility/24_final_gate_ablation/
  24e_oof_clinical_coherence_strict/
    observed_drug_mapping.csv
    protocol_drug_mapping.csv
    exact_per_patient.csv
    protocol_per_patient.csv
    exact_hitk_summary.csv
    protocol_hitk_summary.csv
    rank_diagnostics_summary.csv
    protocol_auc_summary.csv
    real_vs_control_hitk_gap_tests.csv
    real_vs_control_protocol_auc_tests.csv
    clinical_coherence_key_results.csv
    run_metadata.json

No 24C all-patient final-model scores are used.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score


BASE = Path("results/gating/drug_aware_utility/24_final_gate_ablation")
DEFAULT_SCORE_DIR = BASE / "24d_oof_full_library_strict"
DEFAULT_PATIENTS = Path(
    "data/processed/frozen/pdt_primary_987_with_obsdrug.parquet"
)
DEFAULT_OUTDIR = BASE / "24e_oof_clinical_coherence_strict"

VARIANTS = (
    "real_gate",
    "shuffled_gate",
    "average_gate",
    "no_gate",
)
CONTROLS = (
    "shuffled_gate",
    "average_gate",
    "no_gate",
)
TOP_KS = (10, 25, 50, 100, 200, 500)

# Preserve the conservative alias vocabulary already used in the PDT branch.
DRUG_ALIASES = {
    "mk2206": ("mk2206", "mk 2206", "mk-2206"),
    "amg386": ("amg386", "amg 386", "amg-386", "trebananib"),
    "tdm1": (
        "tdm1", "t dm1", "t-dm1",
        "trastuzumab emtansine", "ado trastuzumab emtansine",
    ),
    "ganitumab": ("ganitumab", "amg479", "amg 479", "amg-479"),
    "ganetespib": ("ganetespib", "sta9090", "sta 9090", "sta-9090"),
    "neratinib": ("neratinib", "hki272", "hki 272", "hki-272"),
    "paclitaxel": ("paclitaxel", "taxol"),
    "carboplatin": ("carboplatin",),
    "pembrolizumab": ("pembrolizumab", "keytruda"),
    "pertuzumab": ("pertuzumab",),
    "trastuzumab": ("trastuzumab", "herceptin"),
    "veliparib": ("veliparib", "abt888", "abt 888", "abt-888"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Strict OOF clinical-coherence validation for the original PDT TRG ablation."
    )
    p.add_argument("--score-dir", type=Path, default=DEFAULT_SCORE_DIR)
    p.add_argument("--patients", type=Path, default=DEFAULT_PATIENTS)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20260820)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def normalize_patient_id(x: Any) -> str:
    s = str(x).strip()
    if re.fullmatch(r"-?\d+\.0", s):
        s = s[:-2]
    return s


def stable_seed(base_seed: int, *parts: Any) -> int:
    """Deterministic per-analysis RNG seed, independent of PYTHONHASHSEED."""
    payload = "|".join([str(base_seed), *(str(x) for x in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def normalize_drug_name(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().strip()
    text = text.replace("+", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compact_name(value: Any) -> str:
    return normalize_drug_name(value).replace(" ", "")


def alias_groups() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for canonical, aliases in DRUG_ALIASES.items():
        root = compact_name(canonical)
        group = {root}
        group.update(compact_name(a) for a in aliases)
        out[root] = {x for x in group if x}
    return out


def build_library_lookup(
    library: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, list[int]], dict[str, set[str]]]:
    exact: dict[str, int] = {}
    compact: dict[str, list[int]] = {}
    for i, raw in enumerate(library["drug"].astype(str)):
        norm = normalize_drug_name(raw)
        comp = compact_name(raw)
        if norm and norm not in exact:
            exact[norm] = i
        if comp:
            compact.setdefault(comp, []).append(i)
    return exact, compact, alias_groups()


def match_drug(
    raw_name: Any,
    library: pd.DataFrame,
    exact_lookup: dict[str, int],
    compact_lookup: dict[str, list[int]],
    groups: dict[str, set[str]],
) -> tuple[str | None, str, str]:
    norm = normalize_drug_name(raw_name)
    comp = compact_name(raw_name)
    if not norm:
        return None, "", "missing"

    if norm in exact_lookup:
        idx = exact_lookup[norm]
        return str(library.iloc[idx]["drug_key"]), str(library.iloc[idx]["drug"]), "exact"

    if comp in compact_lookup and len(compact_lookup[comp]) == 1:
        idx = compact_lookup[comp][0]
        return str(library.iloc[idx]["drug_key"]), str(library.iloc[idx]["drug"]), "compact_exact"

    candidates = {comp}
    for canonical, aliases in groups.items():
        if comp == canonical or comp in aliases:
            candidates.update(aliases)
            candidates.add(canonical)

    idxs: list[int] = []
    for c in candidates:
        idxs.extend(compact_lookup.get(c, []))
    idxs = sorted(set(idxs))
    if len(idxs) == 1:
        idx = idxs[0]
        return str(library.iloc[idx]["drug_key"]), str(library.iloc[idx]["drug"]), "alias"

    # Conservative unique containment fallback only for reasonably specific names.
    if len(comp) >= 6:
        contained = []
        for i, raw in enumerate(library["drug"].astype(str)):
            lc = compact_name(raw)
            if comp in lc or lc in comp:
                contained.append(i)
        contained = sorted(set(contained))
        if len(contained) == 1:
            idx = contained[0]
            return str(library.iloc[idx]["drug_key"]), str(library.iloc[idx]["drug"]), "unique_containment"

    return None, "", "unmapped"


def recover_positional_patient_ids(patients: pd.DataFrame) -> pd.DataFrame:
    out = patients.copy().reset_index(drop=True)
    if "patient_id" in out.columns:
        out["patient_id"] = out["patient_id"].map(normalize_patient_id)
    else:
        out.insert(0, "patient_id", np.arange(len(out)).astype(str))
    return out


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    ok = np.isfinite(score)
    y = y[ok]
    score = score[ok]
    if len(y) == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def permutation_gap_p(
    y: np.ndarray,
    hit: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> float:
    y = np.asarray(y, dtype=int)
    hit = np.asarray(hit, dtype=float)
    resp = y == 1
    non = y == 0
    obs = float(hit[resp].mean() - hit[non].mean())

    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        null = float(hit[yp == 1].mean() - hit[yp == 0].mean())
        ge += int(null >= obs - 1e-15)
    return float((ge + 1) / (n_perm + 1))


def paired_gap_difference_permutation_p(
    y: np.ndarray,
    hit_real: np.ndarray,
    hit_control: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    y = np.asarray(y, dtype=int)
    r = np.asarray(hit_real, dtype=float)
    c = np.asarray(hit_control, dtype=float)

    def gap(v, labels):
        return float(v[labels == 1].mean() - v[labels == 0].mean())

    gr = gap(r, y)
    gc = gap(c, y)
    obs = gr - gc

    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        null = gap(r, yp) - gap(c, yp)
        ge += int(null >= obs - 1e-15)

    return gr, gc, obs, float((ge + 1) / (n_perm + 1))


def bootstrap_auc_ci(
    y: np.ndarray,
    score: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    n = len(y)
    vals = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if np.unique(yb).size < 2:
            continue
        vals.append(roc_auc_score(yb, score[idx]))

    if not vals:
        return float("nan"), float("nan")
    return tuple(np.percentile(vals, [2.5, 97.5]).astype(float))


def permutation_auc_p(
    y: np.ndarray,
    score: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> float:
    obs = safe_auc(y, score)
    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        null = safe_auc(yp, score)
        ge += int(null >= obs - 1e-15)
    return float((ge + 1) / (n_perm + 1))


def paired_auc_difference_permutation_p(
    y: np.ndarray,
    real_score: np.ndarray,
    control_score: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    ar = safe_auc(y, real_score)
    ac = safe_auc(y, control_score)
    obs = ar - ac

    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        null = safe_auc(yp, real_score) - safe_auc(yp, control_score)
        ge += int(null >= obs - 1e-15)

    return ar, ac, obs, float((ge + 1) / (n_perm + 1))


def rank_scores_tie_aware(scores: pd.DataFrame) -> pd.DataFrame:
    df = scores.copy()
    # Mid-rank is primary; worst rank is retained as conservative diagnostic.
    g = df.groupby("patient_id", sort=False)["pcr_score"]
    df["rank_mid"] = g.rank(method="average", ascending=False)
    df["rank_worst"] = g.rank(method="max", ascending=False)

    counts = g.transform("size").astype(float)
    df["rank_percentile"] = np.where(
        counts > 1,
        (df["rank_mid"] - 1.0) / (counts - 1.0),
        0.0,
    )
    return df


def tie_diagnostics(scores: pd.DataFrame, variant: str) -> dict[str, Any]:
    grp = scores.groupby("patient_id", sort=False)["pcr_score"]
    sizes = grp.size()
    nunique = grp.nunique(dropna=False)
    unique_fraction = (nunique / sizes).astype(float)

    # Largest exact-score tie block per patient.
    tie_sizes = (
        scores.groupby(["patient_id", "pcr_score"], sort=False)
        .size()
        .groupby(level=0)
        .max()
    )
    max_tie_fraction = tie_sizes / sizes

    return {
        "variant": variant,
        "patients": int(sizes.size),
        "drugs_per_patient": int(sizes.iloc[0]),
        "median_unique_score_fraction": float(unique_fraction.median()),
        "patients_all_scores_tied": int((nunique == 1).sum()),
        "median_largest_tie_fraction": float(max_tie_fraction.median()),
        "max_largest_tie_fraction": float(max_tie_fraction.max()),
    }


def build_exact_mapping(
    patients: pd.DataFrame,
    score_patient_ids: set[str],
    library: pd.DataFrame,
    exact_lookup,
    compact_lookup,
    groups,
) -> pd.DataFrame:
    if "observed_drug_raw" not in patients.columns:
        raise KeyError(
            "Frozen patient table has no observed_drug_raw column. "
            "24E intentionally does not infer the strict exact endpoint."
        )

    rows = []
    sub = patients[patients["patient_id"].isin(score_patient_ids)].copy()
    for _, row in sub.iterrows():
        key, matched, method = match_drug(
            row["observed_drug_raw"],
            library,
            exact_lookup,
            compact_lookup,
            groups,
        )
        rows.append({
            "patient_id": normalize_patient_id(row["patient_id"]),
            "pcr_binary": int(pd.to_numeric(row["pcr_binary"], errors="raise")),
            "observed_drug_raw": row["observed_drug_raw"],
            "matched_drug_key": key,
            "matched_lincs_drug": matched,
            "mapping_method": method,
            "mapped": key is not None,
        })

    return pd.DataFrame(rows)


def build_protocol_mapping(
    patients: pd.DataFrame,
    score_patient_ids: set[str],
    library: pd.DataFrame,
    exact_lookup,
    compact_lookup,
    groups,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    protocol_cols = [c for c in patients.columns if str(c).upper().startswith("DRUG__")]
    if not protocol_cols:
        raise KeyError("Frozen patient table contains no DRUG__ protocol columns.")

    drug_map_rows = []
    col_to_key: dict[str, str | None] = {}

    for col in protocol_cols:
        raw = str(col).split("DRUG__", 1)[1]
        key, matched, method = match_drug(
            raw, library, exact_lookup, compact_lookup, groups
        )
        col_to_key[col] = key
        drug_map_rows.append({
            "protocol_column": col,
            "protocol_drug_raw": raw,
            "matched_drug_key": key,
            "matched_lincs_drug": matched,
            "mapping_method": method,
            "mapped": key is not None,
        })

    patient_rows = []
    sub = patients[patients["patient_id"].isin(score_patient_ids)].copy()

    for _, row in sub.iterrows():
        pid = normalize_patient_id(row["patient_id"])
        y = int(pd.to_numeric(row["pcr_binary"], errors="raise"))

        active_cols = []
        mapped_keys = []
        mapped_names = []

        for col in protocol_cols:
            val = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
            if pd.notna(val) and float(val) > 0:
                active_cols.append(col)
                key = col_to_key[col]
                if key is not None:
                    mapped_keys.append(key)
                    # human-readable matched name
                    m = next(
                        (
                            d["matched_lincs_drug"]
                            for d in drug_map_rows
                            if d["protocol_column"] == col
                        ),
                        "",
                    )
                    mapped_names.append(m)

        # De-duplicate in case aliases map multiple columns to same LINCS drug.
        mapped_keys = list(dict.fromkeys(mapped_keys))
        mapped_names = list(dict.fromkeys(mapped_names))

        patient_rows.append({
            "patient_id": pid,
            "pcr_binary": y,
            "n_active_protocol_columns": len(active_cols),
            "active_protocol_columns": ";".join(active_cols),
            "n_mapped_protocol_drugs": len(mapped_keys),
            "mapped_protocol_drug_keys": ";".join(mapped_keys),
            "mapped_protocol_drugs": ";".join(mapped_names),
            "protocol_evaluable": len(mapped_keys) > 0,
        })

    return pd.DataFrame(drug_map_rows), pd.DataFrame(patient_rows)


def evaluate_variant(
    variant: str,
    score_path: Path,
    exact_map: pd.DataFrame,
    protocol_patient_map: pd.DataFrame,
    n_perm: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[dict], dict, dict]:
    scores = pd.read_parquet(score_path).copy()
    required = {
        "patient_id", "drug", "drug_key", "pcr_score",
        "pcr_binary", "outer_fold", "gate_variant",
    }
    missing = required - set(scores.columns)
    if missing:
        raise KeyError(f"{variant}: score file missing columns {sorted(missing)}")

    scores["patient_id"] = scores["patient_id"].map(normalize_patient_id)
    scores["drug_key"] = scores["drug_key"].astype(str)

    if scores["patient_id"].nunique() != 624:
        raise RuntimeError(f"{variant}: expected 624 OOF patients.")
    if scores["drug_key"].nunique() != 3738:
        raise RuntimeError(f"{variant}: expected 3,738 candidate drugs.")
    if scores.duplicated(["patient_id", "drug_key"]).any():
        raise RuntimeError(f"{variant}: duplicate patient-drug rows.")
    if scores["pcr_score"].isna().any():
        raise RuntimeError(f"{variant}: missing scores.")

    diag = tie_diagnostics(scores, variant)
    ranked = rank_scores_tie_aware(scores)

    # --------------------------------------------------------------
    # Exact observed drug
    # --------------------------------------------------------------
    em = exact_map[exact_map["mapped"]].copy()
    exact = em.merge(
        ranked[
            [
                "patient_id", "drug", "drug_key", "pcr_score",
                "rank_mid", "rank_worst", "rank_percentile",
                "outer_fold",
            ]
        ],
        left_on=["patient_id", "matched_drug_key"],
        right_on=["patient_id", "drug_key"],
        how="left",
        validate="one_to_one",
    )
    if exact["rank_mid"].isna().any():
        bad = exact.loc[exact["rank_mid"].isna(), "patient_id"].head(10).tolist()
        raise RuntimeError(f"{variant}: mapped exact drugs missing ranks for {bad}")
    exact["variant"] = variant

    # --------------------------------------------------------------
    # Protocol set: explode mapped keys, pull ranks, retain best rank.
    # --------------------------------------------------------------
    pm = protocol_patient_map[
        protocol_patient_map["protocol_evaluable"]
    ].copy()

    long_rows = []
    for _, row in pm.iterrows():
        keys = [x for x in str(row["mapped_protocol_drug_keys"]).split(";") if x]
        for key in keys:
            long_rows.append({
                "patient_id": row["patient_id"],
                "pcr_binary": row["pcr_binary"],
                "protocol_drug_key": key,
                "n_mapped_protocol_drugs": row["n_mapped_protocol_drugs"],
                "mapped_protocol_drugs": row["mapped_protocol_drugs"],
            })
    proto_long = pd.DataFrame(long_rows)

    proto_scored = proto_long.merge(
        ranked[
            [
                "patient_id", "drug", "drug_key", "pcr_score",
                "rank_mid", "rank_worst", "rank_percentile",
                "outer_fold",
            ]
        ],
        left_on=["patient_id", "protocol_drug_key"],
        right_on=["patient_id", "drug_key"],
        how="left",
        validate="many_to_one",
    )
    if proto_scored["rank_mid"].isna().any():
        raise RuntimeError(f"{variant}: mapped protocol drugs missing OOF ranks.")

    # Best protocol drug = smallest rank_mid. Stable sort only resolves exact
    # equal mid-ranks for choosing the representative row; the rank itself is
    # already tie-aware.
    proto_scored = proto_scored.sort_values(
        ["patient_id", "rank_mid", "protocol_drug_key"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    protocol = proto_scored.groupby("patient_id", as_index=False).first()
    protocol = protocol.rename(columns={
        "protocol_drug_key": "best_protocol_drug_key",
        "drug": "best_protocol_lincs_drug",
        "pcr_score": "best_protocol_score",
        "rank_mid": "best_protocol_rank_mid",
        "rank_worst": "best_protocol_rank_worst",
        "rank_percentile": "best_protocol_rank_percentile",
    })
    protocol["variant"] = variant
    protocol["protocol_coherence_score"] = (
        1.0 - protocol["best_protocol_rank_percentile"]
    )

    # --------------------------------------------------------------
    # Hit@K summaries
    # --------------------------------------------------------------
    exact_rows = []
    protocol_rows = []

    for endpoint, frame, rank_col, sink in (
        ("exact_observed_drug", exact, "rank_mid", exact_rows),
        ("protocol_set", protocol, "best_protocol_rank_mid", protocol_rows),
    ):
        y = frame["pcr_binary"].to_numpy(dtype=int)

        for k in TOP_KS:
            hit = (frame[rank_col].to_numpy(float) <= k).astype(int)
            resp = y == 1
            non = y == 0

            hr = float(hit[resp].mean())
            hn = float(hit[non].mean())
            gap = hr - hn

            # Separate deterministic RNG stream per cell for reproducibility.
            rng = np.random.default_rng(stable_seed(seed, variant, endpoint, k, "hit_gap"))
            perm_p = permutation_gap_p(y, hit, n_perm, rng)

            a = int(((y == 1) & (hit == 1)).sum())
            b = int(((y == 1) & (hit == 0)).sum())
            c = int(((y == 0) & (hit == 1)).sum())
            d = int(((y == 0) & (hit == 0)).sum())
            _, fisher_p = fisher_exact([[a, b], [c, d]], alternative="greater")

            sink.append({
                "variant": variant,
                "endpoint": endpoint,
                "K": k,
                "patients": int(len(frame)),
                "responders": int(resp.sum()),
                "nonresponders": int(non.sum()),
                "hit_rate_all": float(hit.mean()),
                "hit_rate_responders": hr,
                "hit_rate_nonresponders": hn,
                "gap_resp_minus_non": gap,
                "permutation_p_one_sided": perm_p,
                "fisher_p_one_sided": float(fisher_p),
            })

    # --------------------------------------------------------------
    # Rank diagnostics
    # --------------------------------------------------------------
    rank_diag = {}

    for endpoint, frame, pct_col in (
        ("exact_observed_drug", exact, "rank_percentile"),
        ("protocol_set", protocol, "best_protocol_rank_percentile"),
    ):
        y = frame["pcr_binary"].to_numpy(dtype=int)
        pct = frame[pct_col].to_numpy(dtype=float)

        r = pct[y == 1]
        n = pct[y == 0]

        if len(r) and len(n):
            mw = mannwhitneyu(r, n, alternative="less")
            mw_u = float(mw.statistic)
            mw_p = float(mw.pvalue)
        else:
            mw_u = float("nan")
            mw_p = float("nan")

        rank_diag[endpoint] = {
            "variant": variant,
            "endpoint": endpoint,
            "patients": int(len(frame)),
            "median_rank_percentile_responders": float(np.median(r)),
            "median_rank_percentile_nonresponders": float(np.median(n)),
            "median_difference_resp_minus_non": float(np.median(r) - np.median(n)),
            "mannwhitney_u": mw_u,
            "mannwhitney_p_one_sided_responders_lower": mw_p,
        }

    # --------------------------------------------------------------
    # Protocol AUROC
    # --------------------------------------------------------------
    y = protocol["pcr_binary"].to_numpy(dtype=int)
    coh = protocol["protocol_coherence_score"].to_numpy(dtype=float)
    auc = safe_auc(y, coh)

    rng_boot = np.random.default_rng(stable_seed(seed, variant, "auc_boot"))
    ci_lo, ci_hi = bootstrap_auc_ci(y, coh, n_bootstrap, rng_boot)

    rng_perm = np.random.default_rng(stable_seed(seed, variant, "auc_perm"))
    auc_perm_p = permutation_auc_p(y, coh, n_perm, rng_perm)

    auc_row = {
        "variant": variant,
        "patients": int(len(protocol)),
        "responders": int((y == 1).sum()),
        "nonresponders": int((y == 0).sum()),
        "protocol_auc": auc,
        "bootstrap_ci95_low": ci_lo,
        "bootstrap_ci95_high": ci_hi,
        "permutation_p_one_sided_auc_gt_0p5": auc_perm_p,
    }

    return (
        exact,
        protocol,
        exact_rows,
        protocol_rows,
        rank_diag,
        {"tie": diag, "auc": auc_row},
    )


def main() -> None:
    args = parse_args()

    if args.n_perm < 1:
        raise ValueError("--n-perm must be >= 1")
    if args.n_bootstrap < 1:
        raise ValueError("--n-bootstrap must be >= 1")

    score_paths = {
        v: args.score_dir / f"{v}_oof_full_library_scores.parquet"
        for v in VARIANTS
    }
    fold_path = args.score_dir / "fold_assignments.csv"

    required = [args.patients, fold_path, *score_paths.values()]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required 24D/clinical inputs:\n"
            + "\n".join(f"  - {p}" for p in missing)
        )

    if args.outdir.exists() and any(args.outdir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{args.outdir} already contains outputs. Use --overwrite intentionally."
        )
    args.outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 112)
    print("24E-PDT-TRG — STRICT OOF CLINICAL-COHERENCE VALIDATION")
    print("=" * 112)
    print(f"24D OOF scores : {args.score_dir}")
    print(f"Patients       : {args.patients}")
    print(f"Output         : {args.outdir}")
    print(f"Top-K          : {TOP_KS}")
    print(f"Permutations   : {args.n_perm}")
    print(f"Bootstraps     : {args.n_bootstrap}")
    print("Primary ranks  : exact-score tie-aware mid-ranks")
    print("-" * 112)

    # ------------------------------------------------------------------
    # Establish canonical score library/patient set from Real OOF.
    # ------------------------------------------------------------------
    real_head = pd.read_parquet(
        score_paths["real_gate"],
        columns=["patient_id", "drug", "drug_key", "pcr_binary", "outer_fold"],
    )
    real_head["patient_id"] = real_head["patient_id"].map(normalize_patient_id)
    score_patient_ids = set(real_head["patient_id"].unique())

    library = (
        real_head[["drug", "drug_key"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if len(library) != 3738:
        raise RuntimeError(f"Expected 3,738 unique drugs; found {len(library)}.")

    if len(score_patient_ids) != 624:
        raise RuntimeError(
            f"Expected 624 OOF patients; found {len(score_patient_ids)}."
        )

    # Check 24D fold assignment consistency.
    folds = pd.read_csv(fold_path)
    folds["patient_id"] = folds["patient_id"].map(normalize_patient_id)
    if set(folds["patient_id"]) != score_patient_ids:
        raise RuntimeError("24D fold_assignments patient set differs from OOF scores.")

    patients = pd.read_parquet(args.patients)
    patients = recover_positional_patient_ids(patients)

    if "pcr_binary" not in patients.columns:
        raise KeyError("Frozen patient table missing pcr_binary.")

    exact_lookup, compact_lookup, groups = build_library_lookup(library)

    exact_map = build_exact_mapping(
        patients, score_patient_ids, library,
        exact_lookup, compact_lookup, groups,
    )
    exact_map.to_csv(args.outdir / "observed_drug_mapping.csv", index=False)

    protocol_drug_map, protocol_patient_map = build_protocol_mapping(
        patients, score_patient_ids, library,
        exact_lookup, compact_lookup, groups,
    )
    protocol_drug_map.to_csv(
        args.outdir / "protocol_drug_mapping.csv", index=False
    )
    protocol_patient_map.to_csv(
        args.outdir / "protocol_patient_mapping.csv", index=False
    )

    exact_mapped_n = int(exact_map["mapped"].sum())
    proto_evaluable_n = int(protocol_patient_map["protocol_evaluable"].sum())

    print(
        f"[OK] Exact observed-drug mapped patients : "
        f"{exact_mapped_n}/{len(exact_map)}"
    )
    print(
        f"[OK] Protocol-set evaluable patients     : "
        f"{proto_evaluable_n}/{len(protocol_patient_map)}"
    )
    print(
        f"[OK] Protocol columns mapped             : "
        f"{int(protocol_drug_map['mapped'].sum())}/{len(protocol_drug_map)}"
    )

    if exact_mapped_n < 600:
        print(
            "[WARN] Fewer than 600 of the 624 OOF patients mapped to an exact "
            "observed LINCS drug. Inspect observed_drug_mapping.csv."
        )
    if proto_evaluable_n < 100:
        raise RuntimeError(
            "Too few protocol-evaluable patients. Inspect protocol mapping "
            "before interpreting clinical coherence."
        )

    # ------------------------------------------------------------------
    # Evaluate each variant sequentially to keep memory bounded.
    # ------------------------------------------------------------------
    all_exact = []
    all_protocol = []
    exact_hit_rows = []
    protocol_hit_rows = []
    rank_diag_rows = []
    tie_rows = []
    auc_rows = []

    for variant in VARIANTS:
        print("\n" + "=" * 80)
        print(f"EVALUATING: {variant}")
        print("=" * 80)

        (
            exact,
            protocol,
            exact_rows,
            protocol_rows,
            rank_diag,
            extras,
        ) = evaluate_variant(
            variant=variant,
            score_path=score_paths[variant],
            exact_map=exact_map,
            protocol_patient_map=protocol_patient_map,
            n_perm=args.n_perm,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

        all_exact.append(exact)
        all_protocol.append(protocol)
        exact_hit_rows.extend(exact_rows)
        protocol_hit_rows.extend(protocol_rows)
        rank_diag_rows.extend(rank_diag.values())
        tie_rows.append(extras["tie"])
        auc_rows.append(extras["auc"])

        # Compact console result.
        eh = pd.DataFrame(exact_rows)
        ph = pd.DataFrame(protocol_rows)
        print("\nExact observed-drug OOF Hit@K:")
        print(
            eh[
                [
                    "K", "hit_rate_responders", "hit_rate_nonresponders",
                    "gap_resp_minus_non", "permutation_p_one_sided",
                ]
            ].to_string(index=False)
        )
        print("\nProtocol-set OOF Hit@K:")
        print(
            ph[
                [
                    "K", "hit_rate_responders", "hit_rate_nonresponders",
                    "gap_resp_minus_non", "permutation_p_one_sided",
                ]
            ].to_string(index=False)
        )
        print(
            f"\nProtocol AUROC = {extras['auc']['protocol_auc']:.4f} "
            f"[{extras['auc']['bootstrap_ci95_low']:.4f}, "
            f"{extras['auc']['bootstrap_ci95_high']:.4f}] | "
            f"perm p={extras['auc']['permutation_p_one_sided_auc_gt_0p5']:.4g}"
        )

    exact_all = pd.concat(all_exact, ignore_index=True)
    protocol_all = pd.concat(all_protocol, ignore_index=True)
    exact_hit = pd.DataFrame(exact_hit_rows)
    protocol_hit = pd.DataFrame(protocol_hit_rows)
    rank_diag = pd.DataFrame(rank_diag_rows)
    tie_diag = pd.DataFrame(tie_rows)
    auc_summary = pd.DataFrame(auc_rows)

    exact_all.to_csv(args.outdir / "exact_per_patient.csv", index=False)
    protocol_all.to_csv(args.outdir / "protocol_per_patient.csv", index=False)
    exact_hit.to_csv(args.outdir / "exact_hitk_summary.csv", index=False)
    protocol_hit.to_csv(args.outdir / "protocol_hitk_summary.csv", index=False)
    rank_diag.to_csv(args.outdir / "rank_diagnostics_summary.csv", index=False)
    tie_diag.to_csv(args.outdir / "tie_diagnostics_summary.csv", index=False)
    auc_summary.to_csv(args.outdir / "protocol_auc_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Direct Real-vs-control paired clinical-coherence superiority tests.
    # ------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("DIRECT REAL-vs-CONTROL CLINICAL-COHERENCE TESTS")
    print("=" * 112)

    pair_hit_rows = []

    for endpoint, frame, rank_col in (
        ("exact_observed_drug", exact_all, "rank_mid"),
        ("protocol_set", protocol_all, "best_protocol_rank_mid"),
    ):
        real = frame[frame["variant"] == "real_gate"][
            ["patient_id", "pcr_binary", rank_col]
        ].copy()

        for control in CONTROLS:
            ctl = frame[frame["variant"] == control][
                ["patient_id", rank_col]
            ].copy()

            merged = real.merge(
                ctl,
                on="patient_id",
                suffixes=("_real", "_control"),
                validate="one_to_one",
            )
            y = merged["pcr_binary"].to_numpy(dtype=int)

            for k in TOP_KS:
                hr = (merged[f"{rank_col}_real"].to_numpy(float) <= k).astype(int)
                hc = (merged[f"{rank_col}_control"].to_numpy(float) <= k).astype(int)

                rng = np.random.default_rng(
                    stable_seed(args.seed, endpoint, control, k, "paired_gap")
                )
                gr, gc, diff, pval = paired_gap_difference_permutation_p(
                    y, hr, hc, args.n_perm, rng
                )
                pair_hit_rows.append({
                    "endpoint": endpoint,
                    "control": control,
                    "K": k,
                    "patients": len(merged),
                    "real_gap": gr,
                    "control_gap": gc,
                    "real_minus_control_gap": diff,
                    "permutation_p_one_sided_real_gap_greater": pval,
                })

    pair_hit = pd.DataFrame(pair_hit_rows)
    pair_hit.to_csv(
        args.outdir / "real_vs_control_hitk_gap_tests.csv", index=False
    )

    pair_auc_rows = []
    real_proto = protocol_all[
        protocol_all["variant"] == "real_gate"
    ][["patient_id", "pcr_binary", "protocol_coherence_score"]].copy()

    for control in CONTROLS:
        ctl = protocol_all[
            protocol_all["variant"] == control
        ][["patient_id", "protocol_coherence_score"]].copy()

        m = real_proto.merge(
            ctl,
            on="patient_id",
            suffixes=("_real", "_control"),
            validate="one_to_one",
        )
        y = m["pcr_binary"].to_numpy(dtype=int)
        sr = m["protocol_coherence_score_real"].to_numpy(float)
        sc = m["protocol_coherence_score_control"].to_numpy(float)

        rng = np.random.default_rng(
            stable_seed(args.seed, control, "paired_auc")
        )
        ar, ac, diff, pval = paired_auc_difference_permutation_p(
            y, sr, sc, args.n_perm, rng
        )
        pair_auc_rows.append({
            "control": control,
            "patients": len(m),
            "real_protocol_auc": ar,
            "control_protocol_auc": ac,
            "real_minus_control_auc": diff,
            "permutation_p_one_sided_real_auc_greater": pval,
        })

    pair_auc = pd.DataFrame(pair_auc_rows)
    pair_auc.to_csv(
        args.outdir / "real_vs_control_protocol_auc_tests.csv", index=False
    )

    # ------------------------------------------------------------------
    # Compact key-results table for manuscript decisions.
    # ------------------------------------------------------------------
    key_rows = []

    for variant in VARIANTS:
        for endpoint_name, summary in (
            ("exact", exact_hit),
            ("protocol", protocol_hit),
        ):
            sub = summary[summary["variant"] == variant]
            for k in (10, 25, 50, 200, 500):
                row = sub[sub["K"] == k].iloc[0]
                key_rows.append({
                    "variant": variant,
                    "endpoint": endpoint_name,
                    "metric": f"Hit@{k}_gap",
                    "value": row["gap_resp_minus_non"],
                    "p_value": row["permutation_p_one_sided"],
                })

        a = auc_summary[auc_summary["variant"] == variant].iloc[0]
        key_rows.append({
            "variant": variant,
            "endpoint": "protocol",
            "metric": "AUROC",
            "value": a["protocol_auc"],
            "p_value": a["permutation_p_one_sided_auc_gt_0p5"],
        })

    key = pd.DataFrame(key_rows)
    key.to_csv(
        args.outdir / "clinical_coherence_key_results.csv", index=False
    )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "score_dir": str(args.score_dir),
        "patients": str(args.patients),
        "outdir": str(args.outdir),
        "variants": list(VARIANTS),
        "top_ks": list(TOP_KS),
        "n_permutations": args.n_perm,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "rank_definition": (
            "Exact-score tie-aware mid-rank descending; lower rank is better. "
            "Worst tie-rank retained as conservative diagnostic."
        ),
        "rank_percentile_definition": (
            "(mid_rank - 1) / (n_drugs - 1); 0=best, 1=worst."
        ),
        "protocol_auc_definition": (
            "AUROC of 1 - best_protocol_rank_percentile against pcr_binary."
        ),
        "exact_mapped_patients": exact_mapped_n,
        "protocol_evaluable_patients": proto_evaluable_n,
        "candidate_drugs": len(library),
        "strict_oof_only": True,
        "uses_24c_final_model_scores": False,
        "gate_architecture": "original_pdt_transition_reversal_gate",
        "comparison_purpose": (
            "Evaluate the original PDT-TRG under the same strict OOF clinical-"
            "coherence definitions used for corrected V0."
        ),
    }
    (args.outdir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Final console summary focused on the paper's decisive comparison.
    # ------------------------------------------------------------------
    print("\nOOF COVERAGE / TIE DIAGNOSTICS")
    print("-" * 112)
    print(tie_diag.to_string(index=False))

    print("\nPROTOCOL AUROC")
    print("-" * 112)
    print(
        auc_summary[
            [
                "variant", "patients", "protocol_auc",
                "bootstrap_ci95_low", "bootstrap_ci95_high",
                "permutation_p_one_sided_auc_gt_0p5",
            ]
        ].to_string(index=False)
    )

    print("\nREAL vs CONTROLS — PROTOCOL AUROC DIFFERENCE")
    print("-" * 112)
    print(pair_auc.to_string(index=False))

    print("\nREAL vs SHUFFLED — HIT@K GAP DIFFERENCE")
    print("-" * 112)
    print(
        pair_hit[pair_hit["control"] == "shuffled_gate"][
            [
                "endpoint", "K", "real_gap", "control_gap",
                "real_minus_control_gap",
                "permutation_p_one_sided_real_gap_greater",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 112)
    print("24E-PDT-TRG COMPLETE")
    print("=" * 112)
    print(
        "Interpretation rule: the strongest evidence for biologically correct "
        "gate assignment is Real > Shuffled on strict OOF clinical-coherence "
        "metrics. Compare the resulting PDT-TRG values directly with the V0 "
        "strict-OOF results; do not infer superiority from raw score dispersion."
    )
    print(f"Results: {args.outdir}")
    print("=" * 112)


if __name__ == "__main__":
    main()
