# scripts/16_lincs_compute_delta_theta_hallmark.py
# Build ΔΘ_drug in Hallmark space from LINCS L5 (GCTX) filtered by cell line + time.
#
# IMPORTANT: LINCS L5 rows are typically Entrez IDs. MSigDB Hallmarks are gene symbols.
# This script maps Entrez -> Symbol using NCBI Homo_sapiens.gene_info.
#
# Outputs:
#   - lincs_delta_theta_hallmark_by_drug_<TAG>.parquet  (drug, n_sigs, 50 DELTA_HALLMARK_* cols)
#   - lincs_drug_aggregation_summary_<TAG>.csv         (drug, n_sigs, status)

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from cmapPy.pandasGEXpress.parse import parse


def parse_cell_from_sig(sig_id: str) -> str:
    # Examples:
    #   RAD001_MCF7_24H:BRD-...:10
    #   ABY001_A549_XH:BRD-...:10:3
    try:
        left = str(sig_id).split(":")[0]
        parts = left.split("_")
        if len(parts) >= 2:
            return parts[1].upper()
    except Exception:
        pass
    return ""


def load_gmt(gmt_path: str) -> dict:
    hallmark = {}
    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0]
            genes = [g.strip().upper() for g in parts[2:] if g.strip()]
            hallmark[name] = set(genes)
    return hallmark


def load_entrez_to_symbol(gene_info_path: str) -> dict:
    """
    NCBI gene_info (Homo_sapiens.gene_info) is tab-delimited, usually WITHOUT a header row.
    Columns (0-based):
      0 tax_id
      1 GeneID
      2 Symbol
      ... (rest not needed)
    We build GeneID -> Symbol for tax_id=9606.
    """
    df = pd.read_csv(
        gene_info_path,
        sep="\t",
        header=None,
        comment="#",
        dtype=str,
        low_memory=False,
    )

    # Ensure at least 3 columns exist
    if df.shape[1] < 3:
        raise ValueError(f"gene_info file looks malformed; expected >=3 columns, got {df.shape[1]}")

    df = df[[0, 1, 2]].copy()
    df.columns = ["tax_id", "GeneID", "Symbol"]

    df = df[df["tax_id"] == "9606"].copy()
    df["GeneID"] = df["GeneID"].astype(str)
    df["Symbol"] = df["Symbol"].astype(str).str.upper()

    m = {}
    for gid, sym in zip(df["GeneID"].values, df["Symbol"].values):
        if gid not in m and sym and sym != "-":
            m[gid] = sym
    return m



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--siginfo", default="data/processed/lincs/siginfo_beta.parquet")
    ap.add_argument("--gctx", default="data/raw/LINCS/level5_beta_trt_cp_n720216x12328.gctx")
    ap.add_argument("--hallmark-gmt", required=True)

    ap.add_argument("--gene-info", required=True, help="Path to NCBI Homo_sapiens.gene_info (unzipped).")

    ap.add_argument("--cell-lines", default="MCF7", help="Comma list like 'MCF7' or 'MCF7,MDAMB231' or 'ALL'")
    ap.add_argument("--time-hours", type=float, default=24.0)
    ap.add_argument("--min-sigs", type=int, default=20)

    ap.add_argument("--outdir", default="data/processed/lincs")
    ap.add_argument("--tag", default="", help="Optional tag for output name. If empty auto from cell/time/min.")
    ap.add_argument("--progress-every", type=int, default=25)
    ap.add_argument("--max-sigs-per-drug", type=int, default=2000, help="Cap sigs per drug to limit runtime/mem.")

    ap.add_argument("--float32", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    np.random.seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cell_arg = args.cell_lines.strip()
    if cell_arg.upper() == "ALL":
        cell_set = None
    else:
        cell_set = set([c.strip().upper() for c in cell_arg.split(",") if c.strip()])

    tag = args.tag.strip()
    if not tag:
        cell_tag = "ALL" if cell_set is None else "_".join(sorted(cell_set))
        tag = f"{cell_tag}{int(args.time_hours)}h_minsigs{args.min_sigs}"

    out_parquet = outdir / f"lincs_delta_theta_hallmark_by_drug_{tag}.parquet"
    out_summary = outdir / f"lincs_drug_aggregation_summary_{tag}.csv"

    print(f"[INFO] Loading siginfo: {args.siginfo}")
    sig = pd.read_parquet(args.siginfo)

    # filter to small molecules
    sig = sig[sig["pert_type"].astype(str).str.lower().eq("trt_cp")].copy()

    # parse cell line from sig_id (robust)
    sig["cell"] = sig["sig_id"].astype(str).apply(parse_cell_from_sig).str.upper()

    # time filter
    sig["pert_time"] = pd.to_numeric(sig["pert_time"], errors="coerce")
    sig["pert_time_unit"] = sig["pert_time_unit"].astype(str).str.lower()
    time_mask = sig["pert_time_unit"].isin(["h", "hr", "hrs", "hour", "hours"]) & np.isclose(sig["pert_time"], args.time_hours)
    sig = sig[time_mask].copy()

    if cell_set is not None:
        sig = sig[sig["cell"].isin(cell_set)].copy()

    # choose drug name: prefer cmap_name, fallback pert_id
    sig["drug"] = sig["cmap_name"].astype(str)
    sig.loc[sig["drug"].str.lower().isin(["nan", "none", ""]), "drug"] = sig["pert_id"].astype(str)

    # group signatures per drug
    drug_counts = sig["drug"].value_counts()
    eligible = drug_counts[drug_counts >= args.min_sigs]

    print(f"[INFO] Loading Hallmark GMT: {args.hallmark_gmt}")
    hallmark = load_gmt(args.hallmark_gmt)
    print(f"[INFO] Hallmark sets loaded: {len(hallmark)}")

    print(f"[INFO] Loading Entrez→Symbol map: {args.gene_info}")
    entrez2sym = load_entrez_to_symbol(args.gene_info)
    print(f"[INFO] Entrez→Symbol entries: {len(entrez2sym):,}")

    print(f"[INFO] Eligible drugs (n_sigs >= {args.min_sigs}): {len(eligible)}")

    # Prepare output holders
    rows = []
    summary_rows = []

    drug_list = eligible.index.tolist()
    t0 = time.time()

    # Precompute hallmark names in stable order
    hallmark_names = sorted(hallmark.keys())
    out_cols = ["drug", "n_sigs"] + [f"DELTA_{hn}" for hn in hallmark_names]

    for k, drug in enumerate(drug_list, start=1):
        dsig = sig[sig["drug"] == drug]["sig_id"].astype(str).tolist()
        n_sigs = len(dsig)

        # optional cap
        if n_sigs > args.max_sigs_per_drug:
            dsig = list(np.random.choice(dsig, size=args.max_sigs_per_drug, replace=False))
            n_sigs_used = len(dsig)
        else:
            n_sigs_used = n_sigs

        status = "ok"
        delta_vec = None

        try:
            g = parse(args.gctx, cid=dsig)
            X = g.data_df  # rows=genes (Entrez), cols=sigs

            # map row ids (Entrez) -> symbols
            entrez = X.index.astype(str)
            sym = [entrez2sym.get(e, None) for e in entrez]
            mask = [s is not None for s in sym]
            if sum(mask) < 2000:
                # too few mapped genes -> something wrong
                status = "gene_map_failed"
                delta_vec = [np.nan] * len(hallmark_names)
            else:
                X2 = X.loc[mask].copy()
                X2.index = pd.Index([sym[i] for i, ok in enumerate(mask) if ok], name="gene_symbol")
                # if duplicates after mapping, average them
                X2 = X2.groupby(X2.index).mean()

                # hallmark scores per signature = mean z-score across genes in set
                scores = []
                genes_avail = set(X2.index.astype(str))
                for hn in hallmark_names:
                    gs = hallmark[hn]
                    inter = list(gs.intersection(genes_avail))
                    if len(inter) < 5:
                        scores.append(np.nan)
                    else:
                        scores.append(float(X2.loc[inter].mean(axis=0).mean()))
                # Here scores are already “delta-like” because L5 is perturbational z.
                # We keep them as ΔΘ.
                delta_vec = scores

        except Exception:
            status = "parse_failed"
            delta_vec = [np.nan] * len(hallmark_names)

        summary_rows.append({"drug": drug, "n_sigs": n_sigs, "n_sigs_used": n_sigs_used, "status": status})

        if status == "ok":
            row = [drug, n_sigs_used] + delta_vec
            rows.append(row)

        if (k % args.progress_every == 0) or (k == len(drug_list)):
            elapsed = (time.time() - t0) / 60.0
            print(f"[PROGRESS] {k}/{len(drug_list)} ({100.0*k/len(drug_list):5.1f}%) | elapsed {elapsed:6.1f} min | drug='{drug}' (n_sigs={n_sigs})")

    # write summary
    ssum = pd.DataFrame(summary_rows)
    ssum.to_csv(out_summary, index=False)

    # write table
    if len(rows) == 0:
        # still write an empty but well-formed parquet
        df_out = pd.DataFrame(columns=out_cols)
    else:
        df_out = pd.DataFrame(rows, columns=out_cols)
        if args.float32:
            for c in df_out.columns:
                if c.startswith("DELTA_"):
                    df_out[c] = df_out[c].astype(np.float32)

    df_out.to_parquet(out_parquet, index=False)

    ok_n = int((ssum["status"] == "ok").sum())
    print("=" * 80)
    print(f"[OK] Wrote ΔΘ_drug Hallmark table: {out_parquet}")
    print(f"[OK] Wrote summary: {out_summary}")
    print(f"[INFO] Final drugs (ok): {ok_n} | Total considered: {len(drug_list)}")
    print(f"[INFO] Total runtime: {(time.time()-t0)/60.0:.1f} minutes")
    print("=" * 80)


if __name__ == "__main__":
    main()
