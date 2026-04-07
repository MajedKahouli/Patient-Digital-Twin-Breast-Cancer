# Validation Summary (Paper-ready)

| Section | Metric | Value | CI95 | Permutation_p(one-sided) | Notes |
| --- | --- | --- | --- | --- | --- |
| Observed-drug rank AUROC | AUROC(-rank_percentile → responder) | 0.339752 | [0.286530, 0.394085] | 1 | n=624 (resp=199, nonresp=425); null_mean=0.500057±0.024608 |
| Observed-drug rank AUROC | Mann–Whitney U p (responders rankpct < nonresp) | 1 |  |  | Uses rank_percentile (lower is better). |
| Observed-drug rank AUROC | Cliff’s delta (on -rank_percentile) | -0.320497 |  |  | Positive => responders tend to have better (lower) ranks. |
| Observed-drug rank AUROC | Weighted mean AUROC (per-observed drug, by n) | 0.342389 |  |  | Weighted by sample size per observed drug. |
| Observed-drug hits | Hit@25 (observed drug in top-K) | resp=0.1156, nonresp=0.0471, gap=0.0685 |  |  | Computed from obs_rank/rank if available. |
| Observed-drug hits | Hit@50 (observed drug in top-K) | resp=0.1508, nonresp=0.0894, gap=0.0613 |  |  | Computed from obs_rank/rank if available. |
| Protocol-set enrichment | AUROC(-best_rank_percentile → responder) | 0.455389 | [0.401564, 0.511014] | 0.962019 | From validation16_protocolset_summary.csv |

## Per-observed-drug AUROC

| drug | n | n_resp | auroc |
| --- | --- | --- | --- |
| paclitaxel | 323 | 96 | 0.31979625550660795 |
| neratinib | 114 | 42 | 0.34259259259259256 |
| mk 2206 | 94 | 35 | 0.46489104116222757 |
| ganetespib | 93 | 26 | 0.2967853042479909 |
