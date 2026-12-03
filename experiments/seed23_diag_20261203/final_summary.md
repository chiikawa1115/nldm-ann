# Seed 23 (`unseen_cell`) 完整診斷與變體實測總結

- 原 `model.pt` 直接重評核對：`exact_match=True`（macro_MAE 差 `0.0`, micro_MAE 差 `0.0`）

| name | shuffle | lr | patience | epochs | best_epoch | best_val_mse | macro_MAE | micro_MAE | macro_R2 | macro_P99RE | median_cell_MAE | BUFx24_MAE | BUFx16f_MAE | BUFx4_MAE | runtime_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original_stored(reeval) | chunked_orig | 0.001 | 8 | 12 | 4 | 0.05261 | 33.25 | 19.96 | 0.7421 | 249 | 23.56 | 179.2 | 96.97 | 88.29 | 2874 |
| v0_repro_defaults(orig_code) | chunked_orig | 0.001 | 8 | 12 | 4 | 0.05261 | 33.25 | 19.96 | 0.7421 | 249 | 23.56 | 179.2 | 96.97 | 88.29 | 2911 |
| v1_patience20_cached | chunked | 0.001 | 20 | 60 | 51 | 0.01891 | 17.15 | 11.31 | 0.9215 | 118.7 | 11.53 | 99.73 | 20.91 | 40.93 | 196.2 |
| v2_lr3e-4_patience20_cached | chunked | 0.0003 | 20 | 60 | 51 | 0.0176 | 16.43 | 11.06 | 0.9288 | 113.3 | 13.72 | 95.35 | 32.49 | 15.45 | 202.4 |
| cached_global_lr1e-3_ep50 | global | 0.001 | 8 | 50 | 49 | 0.01103 | 13.41 | 9.544 | 0.9319 | 83.23 | 7.039 | 139.8 | 30.13 | 6.215 | 154.8 |
| v3_global_lr3e-4_patience20_cached | global | 0.0003 | 20 | 60 | 54 | 0.01233 | 13.54 | 9.622 | 0.9409 | 99.26 | 9.47 | 99.33 | 34.36 | 6.819 | 179.3 |
