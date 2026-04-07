# scripts/17_dt_simulate_theta_prime_and_rank_drugs.py
# Train a DT utility scorer on observed (patient, drug) pairs using:
#   features = [Θ, ΔΘ_drug, Θ⊙ΔΘ_drug]
# Then score all LINCS drugs per patient.
#
# Adds:
#   --calibrate : isotonic calibration via CV on the observed pairs
# Outputs:
#   - patient_drug_scores.parquet (patient_id, drug, pcr_score_raw, pcr_score_cal)
#   - top_<k>_drugs_per_patient.csv (uses calibrated if available)

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV


def normalize_name(x: str) -> str:
    return str(x).strip().lower().replace("_", " ").replace("-", " ")


def pick_patient_ids(dfp: pd.DataFrame, id_col: str, outdir: Path) -> pd.Series:
    if id_col and id_col in dfp.columns:
        return dfp[id_col].astype(str)
    print("[WARN] No patient id column found in patients table. Using row index as patient_id.")
    patient_id = pd.Series([str(i) for i in range(len(dfp))], index=dfp.index, name="patient_id")
    map_path = outdir / "patient_id_mapping_from_index.csv"
    pd.DataFrame({"row_index": np.arange(len(dfp)), "patient_id": patient_id.values}).to_csv(map_path, index=False)
    print(f"[OK] Wrote index→patient_id mapping: {map_path}")
    return patient_id


def infer_observed_drug(dfp: pd.DataFrame, arm_col: str) -> pd.Series:
    # Prefer DRUG__ one-hot if present
    drug_cols = [c for c in dfp.columns if c.startswith("DRUG__")]
    if len(drug_cols) > 0:
        M = dfp[drug_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
        idx = M.argmax(axis=1)
        mx = M.max(axis=1)
        obs = []
        for i in range(len(dfp)):
            if mx[i] <= 0:
                obs.append(None)
            else:
                obs.append(drug_cols[int(idx[i])].replace("DRUG__", ""))
        return pd.Series(obs, index=dfp.index, name="observed_drug").astype(object)

    if arm_col not in dfp.columns:
        raise ValueError("No DRUG__ cols and no arm col to infer observed drug.")
    return dfp[arm_col].astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", default="data/processed/frozen/pdt_primary_987.parquet")
    ap.add_argument("--lincs", default="data/processed/lincs/lincs_delta_theta_hallmark_by_drug.parquet")
    ap.add_argument("--outdir", default="data/processed/dt_sim")

    ap.add_argument("--label-col", default="pcr_binary")
    ap.add_argument("--arm-col", default="arm")
    ap.add_argument("--id-col", default="")
    ap.add_argument("--topk", type=int, default=20)

    ap.add_argument("--hallmark-prefix", default="HALLMARK_")
    ap.add_argument("--delta-prefix", default="DELTA_HALLMARK_")
    ap.add_argument("--float32", action="store_true")
    ap.add_argument("--seed", type=int, default=13)

    ap.add_argument("--calibrate", action="store_true",
                    help="Apply isotonic calibration (CV) on observed (patient, drug) training pairs.")
    ap.add_argument("--calib-cv", type=int, default=3)

    ap.add_argument("--chunk-drugs", type=int, default=25,
                    help="Progress print every N drugs.")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dfp = pd.read_parquet(args.patients)
    dfl = pd.read_parquet(args.lincs)

    # patient ids
    patient_id = pick_patient_ids(dfp, args.id_col, outdir)

    if args.label_col not in dfp.columns:
        raise ValueError(f"Missing label col {args.label_col} in patients table")
    y = dfp[args.label_col].astype(int).to_numpy()

    # Θ (hallmarks)
    theta_cols = [c for c in dfp.columns if c.startswith(args.hallmark_prefix)]
    if len(theta_cols) == 0:
        raise ValueError("No hallmark cols found in patients table.")
    X_theta = dfp[theta_cols].apply(pd.to_numeric, errors="coerce").to_numpy()

    # ΔΘ (align by hallmark suffix)
    if "drug" not in dfl.columns:
        raise ValueError("LINCS table must have a 'drug' column")
    delta_cols = [c for c in dfl.columns if c.startswith(args.delta_prefix)]

    theta_suffix = [c.replace(args.hallmark_prefix, "") for c in theta_cols]
    delta_map = {c.replace(args.delta_prefix, ""): c for c in delta_cols}

    aligned_delta_cols = []
    for sfx in theta_suffix:
        if sfx not in delta_map:
            raise ValueError(f"Could not align hallmark '{sfx}' between Θ and ΔΘ.")
        aligned_delta_cols.append(delta_map[sfx])

    drugs = dfl["drug"].astype(str).tolist()
    D = dfl[aligned_delta_cols].apply(pd.to_numeric, errors="coerce").to_numpy()

    if args.float32:
        X_theta = X_theta.astype(np.float32, copy=False)
        D = D.astype(np.float32, copy=False)

    # observed drug per patient
    observed_drug = infer_observed_drug(dfp, args.arm_col)

    # map drug name to LINCS row (normalized match)
    drug_to_row = {str(d): i for i, d in enumerate(drugs)}
    drug_to_row_norm = {normalize_name(d): i for i, d in enumerate(drugs)}

    def resolve_drug(name):
        if name is None or (isinstance(name, float) and np.isnan(name)):
            return None
        s = str(name)
        if s in drug_to_row:
            return drug_to_row[s]
        return drug_to_row_norm.get(normalize_name(s), None)

    # Build training set on observed (patient, drug)
    X_train, y_train = [], []
    miss = 0
    for i in range(len(dfp)):
        j = resolve_drug(observed_drug.iloc[i])
        if j is None:
            miss += 1
            continue
        theta = X_theta[i]
        delta = D[j]
        inter = theta * delta
        X_train.append(np.concatenate([theta, delta, inter], axis=0))
        y_train.append(y[i])

    X_train = np.vstack(X_train)
    y_train = np.array(y_train, dtype=int)

    if len(y_train) < 100:
        raise RuntimeError(f"Too few mapped observed drugs for training: {len(y_train)} (missing={miss}).")

    print(f"[OK] Training DT utility scorer (Θ,ΔΘ,Θ⊙ΔΘ) on observed pairs: {len(y_train)} mapped | missing={miss}")

    base = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True)),
        ("lr", LogisticRegression(
            max_iter=5000,
            solver="liblinear",
            class_weight="balanced",
            random_state=args.seed
        )),
    ])

    # raw model
    base.fit(X_train, y_train)
    print("[OK] Trained raw DT utility scorer.")

    cal = None
    if args.calibrate:
        # CV calibration on observed pairs
        cal = CalibratedClassifierCV(
            estimator=Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler(with_mean=True)),
                ("lr", LogisticRegression(
                    max_iter=5000,
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=args.seed
                )),
            ]),
            method="isotonic",
            cv=args.calib_cv
        )
        cal.fit(X_train, y_train)
        print(f"[OK] Trained calibrated scorer (isotonic, cv={args.calib_cv}).")

    # Score all drugs for all patients (vectorized per drug)
    n_pat = X_theta.shape[0]
    n_drug = len(drugs)
    print(f"[INFO] Patients: {n_pat} | Hallmarks: {len(theta_cols)} | Drugs: {n_drug}")
    print("[INFO] Starting simulation + scoring...")

    scores = []
    t0 = time.time()

    for j in range(n_drug):
        delta = D[j].reshape(1, -1)
        Delta_mat = np.repeat(delta, n_pat, axis=0)
        Inter = X_theta * Delta_mat
        X_feat = np.concatenate([X_theta, Delta_mat, Inter], axis=1)

        proba_raw = base.predict_proba(X_feat)[:, 1]
        proba_cal = cal.predict_proba(X_feat)[:, 1] if cal is not None else proba_raw

        # store
        for i in range(n_pat):
            scores.append((str(patient_id.iloc[i]), drugs[j], float(proba_raw[i]), float(proba_cal[i])))

        if (j + 1) % args.chunk_drugs == 0 or (j + 1) == n_drug:
            print(f"[INFO] Scored {j+1}/{n_drug} drugs ({100.0*(j+1)/n_drug:5.1f}%).")

    scores_df = pd.DataFrame(scores, columns=["patient_id", "drug", "pcr_score_raw", "pcr_score"])
    out_scores = outdir / "patient_drug_scores.parquet"
    scores_df.to_parquet(out_scores, index=False)
    print(f"[OK] Scores written: {out_scores}")

    # Top-K per patient using calibrated score (pcr_score)
    top = (
        scores_df.sort_values(["patient_id", "pcr_score"], ascending=[True, False])
                 .groupby("patient_id", as_index=False)
                 .head(args.topk)
    )
    out_topk = outdir / f"top_{args.topk}_drugs_per_patient.csv"
    top.to_csv(out_topk, index=False)
    print(f"[OK] Top-{args.topk} per patient written: {out_topk}")

    print("=" * 80)
    print(f"[OK] Total time: {(time.time()-t0)/60.0:.1f} minutes")
    print("=" * 80)


if __name__ == "__main__":
    main()
