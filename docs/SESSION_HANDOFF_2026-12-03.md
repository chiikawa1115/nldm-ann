# Session Handoff（2026-12-04 01:02 — 全數完成）

> **專案位置**：`C:\Users\User\claude_project\nldm-ann`  
> **Git 分支**：`plan-v4`（已 pull 至 `c817253`，origin: `https://github.com/chiikawa1115/nldm-ann`）  
> **主機環境**：原 ANN 訓練主機，GTX 1070 8GB、`torch 2.14.1+cu126`、Python `F:\ana\envs\nldm-v4\python.exe`  
> **資料集**：`data/processed/asap7_nldm.parquet`（12,073,208 rows，200 `cell_base`，SHA-256 `79ae211cec386a170455f6fdf0d38c1043d835786408d5aa93c94a1bec855ba5`）

---

## 1. 本次會話已完成並驗證之成果

### A. 原 `model.pt` 載入與重現性驗證（VERIFIED）
- 直接以凍結檔 `src/evaluate_global.py` 重評 `experiments/asap7_generalization_v1/runs/unseen_cell_seed23_modelseed23/model.pt`：與原儲存 `metrics.json` **完全一致（`macro_MAE_abs_diff = 0.0`、`micro_MAE_abs_diff = 0.0`、`macro_R2_abs_diff = 0.0`）**。
- 原程式重訓 `v0_repro_defaults`（12 epochs，2,910.72 s）亦逐位元重現原始結果（`macro_MAE = 33.25263251197354`）。

### B. 瓶頸拆解與特徵快取加速實測（Teamwork Gate 1 PASS / Gate 2 PASS_WITH_NOTES）
- **純 CPU 瓶頸拆解**（`experiments/cache_benchmark_20261203/cpu_bottleneck.json`）：
  - 單 epoch 純 CPU 資料管線耗時 **238.80 s**（佔原基準 239.50 s 的 **99.71%**），其中 `build_feature_frame` 佔 161.42 s（67.6%，光 `boolean_function_features` regex 佔 91.4%）、`partition_labels + validation_mask` 佔 47.59 s（19.9%）、讀檔與整理佔 24.80 s（10.4%）。
- **12M 列特徵快取**（`data/cache/asap7_nldm_f32/`，總計 2.19 GiB，一次性建置耗時 **293.26 s**）：
  - 4 種切分模式筆數 100% 吻合；normalization `x_mean`/`y_mean`/`y_std` 差 0.0，`x_std` 最大相對差 `8.96e-11`。
- **GTX 1070 8GB 實測加速**（`experiments/cache_benchmark_20261203/gpu_benchmark.json`）：
  - `mmap + chunked`：**10.36 s/epoch**（**23.1×**，VRAM 0.04 GiB）
  - `cpu_pinned + chunked`：**4.07 s/epoch**（**58.9×**，VRAM 0.09 GiB）
  - `gpu_resident + chunked`：**3.33 s/epoch**（**72.0×**，VRAM 1.73 GiB / 8 GiB；與 `evaluate_global.py` 評估指標差 `0.0`）
  - `gpu_resident + global`：**2.80 s/epoch**（**85.6×**，VRAM 2.15 GiB / 8 GiB）
  - 純 GPU 計算微基準（1,130 steps）僅 **2.53 s/epoch**，**結論：本機 GTX 1070 + 快取已足夠，不值得搬去 Colab T4/L4**。

### C. Seed 23 (`unseen_cell`) 完整變體診斷（`experiments/seed23_diag_20261203/final_summary.md`）

| Variant | Shuffle | LR | Patience | Ep (Best) | Best Val | Macro MAE (ps) | Micro MAE (ps) | Macro R² | Macro P99RE (%) | BUFx24 MAE (ps) | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original_stored(reeval)` | chunked_orig | 1e-3 | 8 | 12 (4) | 0.0526 | 33.25 | 19.96 | 0.7421 | 249.0 | 179.2 | 2,874 |
| `v0_repro_defaults` | chunked_orig | 1e-3 | 8 | 12 (4) | 0.0526 | 33.25 | 19.96 | 0.7421 | 249.0 | 179.2 | 2,911 |
| `v1_patience20_cached` | chunked | 1e-3 | 20 | 60 (51) | 0.0189 | 17.15 | 11.31 | 0.9215 | 118.7 | 99.7 | 196 |
| `v2_lr3e-4_patience20_cached` | chunked | 3e-4 | 20 | 60 (51) | 0.0176 | 16.43 | 11.06 | 0.9288 | 113.3 | 95.4 | 202 |
| `cached_global_lr1e-3_ep50` | global | 1e-3 | 8 | 50 (49) | 0.0110 | **13.41** | **9.54** | 0.9319 | **83.2** | 139.8 | 155 |
| `v3_global_lr3e-4_patience20_cached` | global | 3e-4 | 20 | 60 (54) | 0.0123 | 13.54 | 9.62 | **0.9409** | 99.3 | 99.3 | 179 |

- **雙重結論**：
  1. 原版 seed 23 表現特別差的主因是 **250k chunk 局部洗牌震盪 + `patience=8` 過早停止（best ep 4）**；調高 patience（→ 16.43 ps）或改全資料集 global shuffle（→ 13.41 ps）皆大幅改善。
  2. **BUF 最大 drive 外推失敗模式確認**：即使在最佳收斂模型下，`BUFx24_ASAP7_75t` 的 MAE 仍高達 **95–140 ps**，為全體最差 cell（見 `buf_extrapolation_failure_mode.md`）。

---

## 2. 新增檔案與保護狀態

- 新增程式與測試（`pytest` CPU 14/14、CUDA 5/5 全通過）：
  - `src/feature_cache.py`
  - `src/train_global_cached.py`
  - `src/benchmark_pipeline.py`
  - `tests/test_cached_pipeline.py`
- 保護狀態：6 個凍結來源檔與 `experiments/asap7_generalization_v1/` **完全未改動**；所有新輸出均隔離在 `experiments/cache_benchmark_20261203/`、`experiments/seed23_diag_20261203/`、`data/cache/asap7_nldm_f32/`。
- 已知小瑕疵（非阻塞）：`train_global_cached.py` 的 `_get_process_memory_bytes()` 在 64-bit Windows 未設 `GetCurrentProcess.restype`，導致 `peak_rss_bytes` 記為 0（VRAM 為精確實測）。

---

## 3. 下一步（回到 Plan v4 主線）

1. 依 `docs/experiment-plan/EXPERIMENT_PLAN.md` 實作 `metrics.py` 的 `|y_true| >= 1 ps` 近零底線規則（不改凍結版時可於 v4 專用評分模組處理）。
2. 執行 Plan v4 **M0**（特徵衝突歸零 + 防洩漏測試 + target 變換鎖定）與 **M1**（`Ridge-log`、`LightGBM`、`Ratio Scaling`、`Ridge+` 強基準）。
3. 將本次驗證成功的 **`gpu_resident` + `global` shuffle** 快取訓練模式套用到 Plan v4 **M2–M3**，預期可把原估 70–120 小時的 GTX 1070 GPU 訓練大幅壓縮至數小時內。
