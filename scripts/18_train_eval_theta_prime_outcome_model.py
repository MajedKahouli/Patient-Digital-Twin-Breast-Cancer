import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    balanced_accuracy_score, brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier


def progress_line(done: int, total: int) -> str:
    pct = 100.0 * done / max(total, 1)
    bar_len = 24
    filled = int(round(bar_len * done / max(total, 1)))
    bar = "#" * filled + "-" * (bar_len - filled)
    return f"[{bar}] {done}/{total} ({pct:5.1f}%)"


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 13):
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(np.mean(values[idx]))
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return float(np.mean(values)), lo, hi


def build_models(class_weight: str | None, seed: int):
    models = {}

    lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True)),
        ("clf", LogisticRegression(
            max_iter=5000,
            solver="liblinear",
            class_weight=class_weight,
            random_state=seed,
        )),
    ])
    lr_grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    models["logreg_theta_prime"] = (lr, lr_grid)

    hgb = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(random_state=seed)),
    ])
    hgb_grid = {
        "clf__learning_rate": [0.03, 0.06, 0.1],
        "clf__max_depth": [2, 3, 4],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__min_samples_leaf": [10, 20, 40],
    }
    models["histgb_theta_prime"] = (hgb, hgb_grid)

    return models


def load_arm_to_drug_map(path: str) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    if "arm" not in df.columns or "drug" not in df.columns:
        raise ValueError(f"arm->drug map must have columns ['arm','drug'] at {path}")
    return {str(a): str(d) for a, d in zip(df["arm"].values, df["drug"].values)}


def normalize_name(x: str) -> str:
    return str(x).strip().lower().replace("_", " ").replace("-", " ")


def infer_drug_from_arm_text(arm_value: str, lincs_drugs_norm: dict[str, str]) -> str | None:
    arm_norm = normalize_name(arm_value)
    hits = []
    for dn_norm, dn_orig in lincs_drugs_norm.items():
        if dn_norm and dn_norm in arm_norm:
            hits.append((len(dn_norm), dn_orig))
    if not hits:
        return None
    hits.sort(reverse=True)
    return hits[0][1]


def determine_observed_drug_per_patient(dfp: pd.DataFrame,
                                       lincs_drugs_norm: dict[str, str],
                                       drug_prefix: str,
                                       arm_col: str,
                                       arm_map: dict[str, str]) -> pd.Series:
    drug_cols = [c for c in dfp.columns if c.startswith(drug_prefix)]
    if len(drug_cols) > 0:
        M = dfp[drug_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
        idx = M.argmax(axis=1)
        maxv = M.max(axis=1)
        chosen = []
        for i in range(M.shape[0]):
            if maxv[i] <= 0:
                chosen.append(np.nan)
            else:
                col = drug_cols[int(idx[i])]
                chosen.append(col.replace(drug_prefix, ""))
        return pd.Series(chosen, index=dfp.index, name="observed_drug")

    if arm_col not in dfp.columns:
        raise ValueError(
            f"No '{drug_prefix}*' columns found and arm column '{arm_col}' is missing."
        )

    arm_vals = dfp[arm_col].astype(str)
    out = []
    for a in arm_vals:
        if arm_map and a in arm_map:
            out.append(arm_map[a])
            continue
        inferred = infer_drug_from_arm_text(a, lincs_drugs_norm)
        out.append(inferred if inferred is not None else np.nan)
    return pd.Series(out, index=dfp.index, name="observed_drug")


def make_feature_matrix(dfp: pd.DataFrame,
                        hallmark_cols: list[str],
                        features_mode: str,
                        arm_col: str) -> tuple[np.ndarray, list[str]]:
    """
    features_mode:
      - 'hallmarks' : only hallmarks
      - 'hallmarks+clinical' : hallmarks + hr/her2/mp + one-hot arm (if exists)
    """
    use_cols = list(hallmark_cols)
    if features_mode == "hallmarks+clinical":
        for c in ["hr", "her2", "mp"]:
            if c in dfp.columns:
                use_cols.append(c)

        # one-hot arm if present (helps match your earlier strong baseline)
        if arm_col in dfp.columns:
            arm_dum = pd.get_dummies(dfp[arm_col].astype(str), prefix="ARM", dummy_na=False)
            X_main = dfp[use_cols].apply(pd.to_numeric, errors="coerce")
            X = pd.concat([X_main, arm_dum], axis=1)
            return X.to_numpy(), list(X.columns)

    X = dfp[use_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    return X, use_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", default="data/processed/frozen/pdt_primary_987.parquet")
    ap.add_argument("--lincs", default="data/processed/lincs/lincs_delta_theta_hallmark_by_drug.parquet")
    ap.add_argument("--outdir", default="data/processed/dt_theta_prime_eval")

    ap.add_argument("--label-col", default="pcr_binary")
    ap.add_argument("--arm-col", default="arm")
    ap.add_argument("--drug-prefix", default="DRUG__")
    ap.add_argument("--arm-map", default="data/processed/mappings/ispy_arm_to_lincs_drug.csv")

    ap.add_argument("--hallmark-prefix", default="HALLMARK_")
    ap.add_argument("--delta-prefix", default="DELTA_HALLMARK_")

    ap.add_argument("--delta-sign", type=int, default=1, choices=[1, -1])
    ap.add_argument("--features", default="hallmarks",
                    choices=["hallmarks", "hallmarks+clinical"],
                    help="Use only hallmarks or hallmarks + clinical + arm one-hot.")

    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--class-weight", default="balanced", choices=["balanced", "none"])
    ap.add_argument("--grid-verbose", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)

    ap.add_argument("--write-theta-prime-table", action="store_true")
    ap.add_argument("--float32", action="store_true")

    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dfp = pd.read_parquet(args.patients)
    if args.label_col not in dfp.columns:
        raise ValueError(f"Missing label col '{args.label_col}' in {args.patients}")

    hallmark_cols = [c for c in dfp.columns if c.startswith(args.hallmark_prefix)]
    if len(hallmark_cols) == 0:
        raise ValueError(f"No Hallmark columns found with prefix '{args.hallmark_prefix}'")

    dfl = pd.read_parquet(args.lincs)
    if "drug" not in dfl.columns:
        raise ValueError("LINCS table must have a 'drug' column")

    delta_cols = [c for c in dfl.columns if c.startswith(args.delta_prefix)]
    if len(delta_cols) == 0:
        raise ValueError(f"No delta columns found with prefix '{args.delta_prefix}' in {args.lincs}")

    hm_suffix = [c.replace(args.hallmark_prefix, "") for c in hallmark_cols]
    delta_map = {c.replace(args.delta_prefix, ""): c for c in delta_cols}
    aligned_delta_cols = []
    for s in hm_suffix:
        if s not in delta_map:
            raise ValueError(f"Could not align hallmark '{s}' between patients and LINCS deltas.")
        aligned_delta_cols.append(delta_map[s])

    dfl = dfl.copy()
    dfl["drug"] = dfl["drug"].astype(str)

    # Diagnostics: NaNs in ΔΘ
    nan_rate = float(np.isnan(dfl[aligned_delta_cols].to_numpy()).mean())
    print(f"[INFO] LINCS ΔΘ NaN rate (aligned cols): {nan_rate:.4f}")

    drug_to_delta = {
        drug: vec
        for drug, vec in zip(dfl["drug"].values, dfl[aligned_delta_cols].to_numpy())
    }
    lincs_drugs_norm = {normalize_name(d): d for d in dfl["drug"].values}

    arm_map = load_arm_to_drug_map(args.arm_map)
    observed_drug = determine_observed_drug_per_patient(
        dfp=dfp,
        lincs_drugs_norm=lincs_drugs_norm,
        drug_prefix=args.drug_prefix,
        arm_col=args.arm_col,
        arm_map=arm_map
    )

    dfp = dfp.copy()
    dfp["observed_drug"] = observed_drug

    n_total = len(dfp)
    n_known = int(dfp["observed_drug"].notna().sum())
    print(f"[INFO] Observed drug mapping coverage: {n_known}/{n_total} ({100*n_known/n_total:.1f}%)")

    # Base Θ features (hallmarks)
    X_theta = dfp[hallmark_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    y = dfp[args.label_col].astype(int).to_numpy()

    if args.float32:
        X_theta = X_theta.astype(np.float32, copy=False)

    # Build D_obs
    D_obs = np.zeros_like(X_theta)
    miss = 0
    for i, d in enumerate(dfp["observed_drug"].values):
        if pd.isna(d):
            miss += 1
            continue
        d = str(d)
        vec = None
        if d in drug_to_delta:
            vec = drug_to_delta[d]
        else:
            dn = normalize_name(d)
            if dn in lincs_drugs_norm:
                vec = drug_to_delta[lincs_drugs_norm[dn]]
        if vec is None:
            miss += 1
            continue
        D_obs[i, :] = vec

    # Replace NaNs in D_obs explicitly
    D_obs = np.nan_to_num(D_obs, nan=0.0)

    if args.float32:
        D_obs = D_obs.astype(np.float32, copy=False)

    # Diagnostics: how strong are deltas?
    delta_abs_mean = float(np.mean(np.abs(D_obs)))
    delta_nonzero_frac = float(np.mean(np.abs(D_obs).sum(axis=1) > 1e-8))
    uniq_drugs = int(dfp["observed_drug"].astype(str).nunique())

    norms = np.linalg.norm(D_obs, axis=1)
    print(f"[INFO] Unique observed drugs: {uniq_drugs}")
    print(f"[INFO] ΔΘ mean(|delta|): {delta_abs_mean:.6f}")
    print(f"[INFO] Patients with non-zero ΔΘ: {delta_nonzero_frac*100:.1f}%")
    print(f"[INFO] ΔΘ norm stats: min={float(norms.min()):.6f} median={float(np.median(norms)):.6f} max={float(norms.max()):.6f}")
    if miss > 0:
        print(f"[WARN] Patients missing ΔΘ lookup (used zeros): {miss}")

    # Build Θ′ (hallmarks only)
    Xp_theta = X_theta + (args.delta_sign * D_obs)

    # If user wants more features, append clinical/arm dummies AFTER Θ′ hallmarks
    if args.features == "hallmarks":
        X_final = Xp_theta
        feat_names = [f"THETA_PRIME_{s}" for s in hm_suffix]
    else:
        # build clinical/arm features from original dfp (not altered)
        X_extra, extra_names = make_feature_matrix(dfp, hallmark_cols=[], features_mode="hallmarks+clinical", arm_col=args.arm_col)
        # X_extra currently includes ONLY clinical + arm if hallmark_cols=[]
        X_final = np.concatenate([Xp_theta, X_extra], axis=1)
        feat_names = [f"THETA_PRIME_{s}" for s in hm_suffix] + extra_names

    if args.write_theta_prime_table:
        out_theta = pd.DataFrame(Xp_theta, columns=[f"THETA_PRIME_{s}" for s in hm_suffix])
        out_theta[args.label_col] = y
        out_theta["observed_drug"] = dfp["observed_drug"].astype(str)
        out_theta["delta_sign"] = args.delta_sign
        out_theta["features_mode"] = args.features
        theta_path = outdir / f"theta_prime_table_{Path(args.patients).stem}__{Path(args.lincs).stem}__sign{args.delta_sign}__{args.features}.parquet"
        out_theta.to_parquet(theta_path, index=False)
        print(f"[OK] Wrote Θ′ hallmark-only table: {theta_path}")

    # Nested CV
    cw = None if args.class_weight == "none" else "balanced"
    models = build_models(class_weight=cw, seed=args.seed)
    outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)

    model_names = list(models.keys())
    total_units = len(model_names) * args.outer_folds
    done_units = 0

    all_fold_preds = []
    metrics_rows = []

    print(f"[INFO] Starting nested CV on Θ′ with features='{args.features}' (n_features={X_final.shape[1]}) ...")
    t0_all = time.time()

    for m_i, (mname, (pipe, grid)) in enumerate(models.items(), start=1):
        print(f"\n[MODEL {m_i}/{len(model_names)}] {mname}")
        fold_metrics = []
        t0_model = time.time()

        for fold, (tr, te) in enumerate(outer.split(X_final, y), start=1):
            print(f"PROGRESS {progress_line(done_units, total_units)} | {mname} fold {fold}/{args.outer_folds}")
            inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + fold)

            gs = GridSearchCV(
                estimator=pipe,
                param_grid=grid,
                scoring="roc_auc",
                cv=inner,
                n_jobs=args.n_jobs,
                refit=True,
                verbose=args.grid_verbose,
            )
            gs.fit(X_final[tr], y[tr])
            best = gs.best_estimator_

            if args.calibrate:
                best = CalibratedClassifierCV(best, method="isotonic", cv=inner)
                best.fit(X_final[tr], y[tr])

            proba = best.predict_proba(X_final[te])[:, 1]
            pred = (proba >= 0.5).astype(int)

            roc = roc_auc_score(y[te], proba)
            pr = average_precision_score(y[te], proba)
            f1 = f1_score(y[te], pred)
            bacc = balanced_accuracy_score(y[te], pred)
            brier = brier_score_loss(y[te], proba)

            fold_metrics.append((roc, pr, f1, bacc, brier))
            all_fold_preds.append(pd.DataFrame({
                "model": mname, "fold": fold,
                "y_true": y[te], "y_pred": pred, "y_proba": proba
            }))

            done_units += 1
            print(f"[FOLD DONE] ROC={roc:.4f} PR={pr:.4f} F1={f1:.4f} BAcc={bacc:.4f} Brier={brier:.4f} | best={gs.best_params_}")

        fm = np.array(fold_metrics)
        roc_m, roc_lo, roc_hi = bootstrap_ci(fm[:, 0], seed=args.seed)
        metrics_rows.append({
            "model": mname,
            "features": args.features,
            "delta_sign": int(args.delta_sign),
            "outer_folds": args.outer_folds,
            "inner_folds": args.inner_folds,
            "calibrated_isotonic": bool(args.calibrate),
            "roc_auc_mean": roc_m, "roc_auc_ci_lo": roc_lo, "roc_auc_ci_hi": roc_hi,
            "pr_auc_mean": float(np.mean(fm[:, 1])),
            "f1_mean": float(np.mean(fm[:, 2])),
            "balanced_acc_mean": float(np.mean(fm[:, 3])),
            "brier_mean": float(np.mean(fm[:, 4])),
            "n_features": int(X_final.shape[1]),
            "patients_mapped_to_lincs": int(n_known),
            "patients_total": int(n_total),
            "lincs_source": str(Path(args.lincs).name),
            "time_minutes_model": float((time.time() - t0_model) / 60.0),
            "delta_abs_mean": delta_abs_mean,
            "delta_nonzero_frac": delta_nonzero_frac,
            "unique_observed_drugs": uniq_drugs,
        })
        print(f"[MODEL DONE] {mname}: ROC-AUC mean={roc_m:.4f}")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("roc_auc_mean", ascending=False)
    preds_df = pd.concat(all_fold_preds, ignore_index=True)

    metrics_path = outdir / f"nestedcv_theta_prime_metrics__{Path(args.patients).stem}__{Path(args.lincs).stem}__sign{args.delta_sign}__{args.features}.csv"
    preds_path = outdir / f"nestedcv_theta_prime_fold_preds__{Path(args.patients).stem}__{Path(args.lincs).stem}__sign{args.delta_sign}__{args.features}.parquet"

    metrics_df.to_csv(metrics_path, index=False)
    preds_df.to_parquet(preds_path, index=False)

    print("\n" + "=" * 80)
    print(f"[OK] Metrics: {metrics_path}")
    print(f"[OK] Fold preds: {preds_path}")
    print(f"[OK] Total time: {(time.time() - t0_all)/60.0:.1f} minutes")
    print("=" * 80)


if __name__ == "__main__":
    main()
