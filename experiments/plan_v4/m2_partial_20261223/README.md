# M2 L1 MLP Partial Snapshot (for Laptop Analysis)

> **Status**: PRELIMINARY PARTIAL SNAPSHOT (`seed 71` is still running on desktop; do NOT treat as final 5-seed result).
> **Timestamp**: `2026-12-23 23:20:11 +0800`
> **Source Commit (locked on desktop)**: `4f78cf8aa7ec7d1f79247bc600728ae15a89bf2a`
> **Unique `git_commit` values in `per_type_metrics.csv`**: `['4f78cf8aa7ec7d1f79247bc600728ae15a89bf2a']`
> **Complete Scored Groups**: E2 **`16 / 20`**, E1 **`3 / 5`** (`E2 primary n_groups = [163]`)
> **Per-type rows exported**: **`1710`** completed models (includes partial in-progress group if any)

## Complete Groups Included

- **E2** (16/20): `E2_LVT_s11`, `E2_LVT_s23`, `E2_LVT_s37`, `E2_LVT_s53`, `E2_RVT_s11`, `E2_RVT_s23`, `E2_RVT_s37`, `E2_RVT_s53`, `E2_SLVT_s11`, `E2_SLVT_s23`, `E2_SLVT_s37`, `E2_SLVT_s53`, `E2_SRAM_s11`, `E2_SRAM_s23`, `E2_SRAM_s37`, `E2_SRAM_s53`
- **E1** (3/5): `E1_seed11_r50_s11`, `E1_seed23_r50_s23`, `E1_seed37_r50_s37`
- **Skipped (incomplete at snapshot time)**: `E1_seed53_r50_s53` (74/86, in progress)

## Files in This Directory

| File | Description |
|---|---|
| `mlp_l1/E2.jsonl` | Official M2/M1 scorer output for complete E2 groups (`primary`, `all`, `common_ratio_sensitivity`) |
| `mlp_l1/E2_per_cell.csv` | Per-cell test metrics for complete E2 groups (compatible with M5-01 error analysis) |
| `mlp_l1/E1.jsonl` | Official M2/M1 scorer output for complete E1 groups (`all`, `l0_tables`) |
| `mlp_l1/E1_per_cell.csv` | Per-cell test metrics for complete E1 groups |
| `per_type_metrics.csv` | One row per completed topology-type model (train/val/test metrics, epochs, timing, VRAM, negative delays) |
| `batch_log.jsonl` | Snapshot of `plan_v4_m2_batch.py` timing & epoch-cap log |
| `summary_partial.json` / `summary_partial.md` | Combined partial `mlp_l1` + full M1 baselines tables (both equal-val-VT and 3:2 seed-weighted) |

Note: `.npz` prediction arrays, `.pt` checkpoints, and feature caches are NOT committed (git-ignored).

## Preliminary E2 `primary` Comparison (Equal-Val-VT `1:1`)

| regime | method | folds | macro_MAE | macro_P90RE_pct | macro_P99RE_pct | macro_R2 |
|---|---|---|---|---|---|---|
| extrapolation | vt_ratio | 2 | 5.8365 | 21.0087 | 126.9476 | 0.9823 |
| extrapolation | mlp_l1 | 2 | 6.9459 | 25.4986 | 64.5393 | 0.9805 |
| extrapolation | ridge_plus_A | 2 | 11.3240 | 27.4482 | 88.1249 | 0.9501 |
| extrapolation | ridge_log_quad | 2 | 13.6431 | 32.8282 | 107.8260 | 0.9135 |
| extrapolation | ridge_log_linear | 2 | 19.3154 | 45.2555 | 118.3120 | 0.8289 |
| extrapolation | lgbm | 2 | 21.3686 | 34.0555 | 99.2386 | 0.8615 |
| extrapolation | ref_copy | 2 | 29.2138 | 59.5544 | 203.1823 | 0.6403 |
| interpolation | vt_ratio | 2 | 3.4725 | 13.5509 | 52.1352 | 0.9937 |
| interpolation | mlp_l1 | 2 | 3.9681 | 17.3023 | 39.7017 | 0.9853 |
| interpolation | ridge_plus_A | 2 | 4.1826 | 11.9923 | 34.8207 | 0.9906 |
| interpolation | ridge_log_quad | 2 | 8.5193 | 23.5699 | 45.3072 | 0.9548 |
| interpolation | ridge_log_linear | 2 | 15.2157 | 39.1010 | 63.2140 | 0.8785 |
| interpolation | ref_copy | 2 | 19.2336 | 35.5804 | 77.5742 | 0.8622 |
| interpolation | lgbm | 2 | 19.2349 | 35.6913 | 76.8931 | 0.8621 |

## Preliminary E1 Comparison (`all` & `l0_tables`)

| scope | method | seeds | macro_MAE | macro_MAE_sd | micro_MAE | macro_P99RE_pct | macro_R2 |
|---|---|---|---|---|---|---|---|
| all | mlp_l1 | 3 | 1.0503 | 0.0253 | 0.3419 | 12.1901 | 0.9994 |
| all | lgbm | 5 | 1.2116 | 0.0228 | 0.4656 | 11.1295 | 0.9987 |
| all | lut_linear | 5 | 1.9758 | 0.0105 | 1.5907 | 31.3176 | 0.9938 |
| all | ridge_log_quad | 5 | 9.6561 | 0.0418 | 8.6548 | 57.9113 | 0.9492 |
| l0_tables | mlp_l1 | 3 | 1.0077 | 0.0124 | 1.0540 | 9.4946 | 0.9993 |
| l0_tables | lgbm | 5 | 1.1652 | 0.0613 | 1.1533 | 8.4373 | 0.9983 |
| l0_tables | lut_linear | 5 | 1.8204 | 0.0429 | 1.7206 | 20.6427 | 0.9937 |
| l0_tables | ridge_log_quad | 5 | 9.1887 | 0.1178 | 9.1014 | 50.2347 | 0.9489 |

## Runs Hitting 3,000-Epoch Cap So Far (6)

| run | best_epoch | epochs_run | total_seconds |
|---|---|---|---|
| `E1_seed11_r50/s11/AO22` | 2999 | 3000 | 98.75 |
| `E1_seed23_r50/s23/AO222` | 2958 | 3000 | 187.87 |
| `E1_seed37_r50/s37/AO22` | 2904 | 3000 | 97.78 |
| `E1_seed37_r50/s37/AO222` | 2973 | 3000 | 165.25 |
| `E1_seed37_r50/s37/MAJ` | 2941 | 3000 | 56.57 |
| `E1_seed37_r50/s37/OA222` | 2902 | 3000 | 166.00 |
