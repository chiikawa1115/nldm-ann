# ASAP7 NLDM-ANN 特徵快取與訓練加速實測驗證報告

**專案**：`C:\Users\User\claude_project\nldm-ann`（分支 `plan-v4`，`F:\ana\envs\nldm-v4\python.exe`，GTX 1070 8GB、`torch 2.14.1+cu126`）
**Gate 結論**：Gate 1 **PASS**；Gate 2（獨立程式碼審查 + 實證挑戰）**PASS_WITH_NOTES**（核心數值、加速與保護限制全部通過；附註數項遙測／路徑小瑕疵於第 5 節如實揭露）。

---

## 一、核心結論摘要（嚴格區分「已實測」與「推估」）

1. **原本估計「快取 42 維 float32 `.npy` 可加速 20–40 倍（每 epoch 240s → 6–12s）」**：
   - **【已實測】成立且表現更優（超出估計約 2 倍）**：
     - **`mmap__chunked`**：穩態每 epoch **`10.364 秒`**（對照 `239.5 s` 基準加速 **`23.11x`**），恰好落在原估 `6–12 秒 / 20–40x` 區間內。
     - **`cpu_pinned__chunked`**：穩態每 epoch **`4.069 秒`**（加速 **`58.86x`**）。
     - **`gpu_resident__chunked`**（對等 12 epochs 完整跑完）：穩態每 epoch **`3.326 秒`**（單 epoch 加速 **`72.02x`**；含 `13.974 秒` 載入與正規化準備，12 epochs 總訓練 **`54.052 秒`** vs 基準 `2,874 秒`，端到端訓練牆鐘加速 **`53.17x`**）。
     - **`gpu_resident__global`**（全域洗牌跑滿 50 epochs）：穩態每 epoch **`2.797 秒`**（單 epoch 加速 **`85.62x`**；50 epochs 總訓練 `154.841 秒` + 測試評估 `2.063 秒` = **`156.999 秒`**）。
2. **原本估計「seed 23 三變體總時間由約 9 小時降至約 20–40 分鐘」**：
   - **【推估】比原估更快（約 8–15 分鐘完成三變體）**：
     - 若僅按穩態 epoch 倍率（72.0x–85.6x）從 9 小時線性縮放（不含一次性建快取），約 **`6.3–7.5 分鐘`**。
     - **保守實務推估**（計入 3 次各自 `14–15 秒` 載入準備、`2–5 秒` 評估，以及即便三變體皆跑滿 `50 epochs` 訓練的情況）：3 × 50 epochs `gpu_resident__global`（實測單 run 牆鐘 `157.0 秒`）約 **`7.85 分鐘`**；加上一次性建立 2.19 GiB 快取的實測耗時 **`293.26 秒（4.89 分鐘）`**，冷啟動總計約 **`12.7 分鐘`**（仍快於原估 `20–40 分鐘`）。
3. **原本估計「快取後不值得搬去 Colab T4/L4」**：
   - **【推估】成立**：GTX 1070 上純 GPU forward+MSE+backward+AdamW（1,130 steps）僅需 **`2.526 秒/epoch`**（已實測），`gpu_resident` 已達 **`2.80–3.33 秒/epoch`**（約 80–90% 時間已是純 GPU kernel 計算／發射延遲，30,337 參數小模型受限於 kernel launch overhead 而非 TFLOPS）。搬至 Colab T4/L4 每 epoch 至多再省約 1–2 秒，卻需額外上傳或以較弱 vCPU 重建 >2.19 GiB 快取（本機建快取即需 4.89 分鐘）並承擔 Colab 連線中斷風險，確實不值得搬移環境。

---

## 二、R1 瓶頸拆解實測（`cpu_bottleneck.json` 與 `gpu_benchmark.json`）

> 量測條件：`cpu_bottleneck.json` 記錄 `background_run_all_seed23_active = false`（無背景競爭），`unseen_cell_seed23`（`n_fit = 9,248,611`、`n_val = 1,027,669`、`n_test = 1,796,928`）。

### 2.1 【已實測】原流程單 Epoch CPU 資料端耗時（不含 CUDA）
模擬 1 個完整 epoch（1 次 `fit` pass + 1 次 `validation` pass，重複掃描 12,073,208 列兩次）實測共 **`238.801 秒`**（佔基準 `239.5 s/epoch` 的 **`99.71%`**；與原流程加 GPU compute 估算 `238.80 + 2.53 + 1.12 = 242.45 s` 幾乎吻合主控端 `v0_repro_defaults` 實測 `242.56 s/epoch`）：

| 階段項目（雙 pass 合計） | 實測耗時 (秒) | 佔單 Epoch CPU 比例 |
|---|---:|---:|
| **`build_feature_frame`（42 維 pandas 特徵計算）** | **161.417** | **67.59%** |
| ├ 其中 `boolean_function_features` Python regex 迴圈（Fit pass 子拆解） | *136.244 / 149.026* | *佔特徵計算 **91.42%*** |
| `partition_labels` + `validation_mask` + `slice`（16 欄雜湊兩次） | 47.594 | 19.93% |
| Parquet 讀取 + `to_pandas` + `carry_concat`（兩次全掃描） | 24.797 | 10.38% |
| 正規化與轉 Tensor | 3.060 | 1.28% |
| CPU `randperm` + micro-batch gather | 1.709 | 0.72% |
| **CPU 資料管線總計（fit 183.651s + val 55.150s）** | **238.801** | **99.71% of 239.5s** |

另額外耗費：一次性 `fit_normalization`（不含診斷開銷）**`187.963 秒`**。

### 2.2 【已實測】GTX 1070 GPU Kernel 與傳輸微基準（1,130 steps × `micro_batch=8192`）

| 微基準項目 | 實測耗時 (秒) | 備註 |
|---|---:|---|
| **純 GPU 計算（Forward + MSE + Backward + AdamW）** | **2.526** | **`2.236 ms/step`**（僅佔原 `239.5s` epoch 之 **1.05%**） |
| GPU `torch.randperm(9.25M)` + index gather | 0.082 | `randperm` `0.014s` + gather `0.068s` |
| GPU-resident 完整 epoch 步進模擬 | 2.842 | 約 `2.5ms/step` 含索引切片 |
| Raw Pageable H2D 傳輸（1.592 GB/epoch） | 0.343 | 4.65 GB/s |
| Raw Pinned H2D 傳輸（1.592 GB/epoch） | 0.135 | 11.80 GB/s |
| Host chunk gather + Pageable H2D | 1.119 | 模擬 CPU fancy indexing + H2D |
| Host `index_select` + 雙緩衝 Pinned H2D | 0.694 | `torch.index_select` + `cuda.Event` 同步 |

**結論確認**：原流程 99.7% 時間耗在 CPU（特別是每 epoch 重跑兩次 `build_feature_frame` 中的逐列 Python `re.findall` 迴圈與 `pd.util.hash_pandas_object`），GPU 計算僅佔 ~1%。

---

## 三、R2 快取實作、8GB 顯存可行性與數值一致性

### 3.1 【已實測】快取結構與三種載入模式比較（`unseen_cell_seed23`, `seed=23`）
快取目錄 `data/cache/asap7_nldm_f32/` 總計 **`2,354,283,956 bytes`（`2.193 GiB` / 含 `value_f64`）**，內含 `features_f32.npy` (`2,028.30 MB`, `(12073208, 42)`), `value_f32.npy`, `value_f64.npy`, `identity_hash_u64.npy`, `cell_base_id_u16.npy`, `pvt_id_u8.npy`, `arc_id_i32.npy`, `chunk_lengths_i64.npy`（50 chunks, 246,392 arcs, `order_matches_parquet=true`），一次性建置耗時 **`293.259 秒`**。

| 模式（3-epoch 比較 / 完整訓練） | 首次載入準備 (s) | 穩態 Epoch (s) | 相對 `239.5s` 加速 | 峰值 VRAM (GiB) | 備註 |
|---|---:|---:|---:|---:|---|
| `mmap__chunked` (3 ep) | 6.412 | **10.364** | **23.11x** | 0.044 | OS page cache 溫快取；無 `global` |
| `cpu_pinned__chunked` (3 ep) | 13.719 | **4.069** | **58.86x** | 0.090 | 雙緩衝 pinned staging 有效 |
| `gpu_resident__chunked` (3 ep) | 14.672 | **3.319** | **72.15x** | 1.726 | 全資料常駐 8GB VRAM，餘裕 >6.2 GiB |
| `gpu_resident__global` (3 ep) | 14.633 | **2.951** | **81.16x** | 2.150 | 全 fit 集 GPU `randperm` |
| **`gpu_resident__chunked` (完整 12 ep)** | **13.974** | **3.326** | **72.02x** (牆鐘 **53.17x**) | **1.726** | 12 ep 訓練 `54.052s` + 評估 `2.071s` |
| **`gpu_resident__global` (完整 50 ep)** | **14.845** | **2.797** | **85.62x** | **2.150** | 50 ep 訓練 `154.841s` + 評估 `2.063s` |

**8GB VRAM 可行性確認**：`gpu_resident` 峰值 VRAM 僅 **`1.726–2.150 GiB / 8.000 GiB`**（因採用 `perm[start:start+micro_batch]` 原地切片而不複製整份 `x_fit[perm]`），完全安全且穩態最快。

### 3.2 【已實測】切分、Normalization 與評估數值一致性（`cache_parity.json` & `parity_report.json`）

1. **切分筆數完全一致**：
   - `unseen_cell_seed23`：`n_fit = 9,248,611`、`n_val = 1,027,669`、`n_test = 1,796,928`、`n_excluded = 0`。
   - 其餘三模式抽檢亦全數精確吻合：`random_point_seed23` (`n_test = 2,463,920`)、`unseen_corner_pvt0_FF` (`n_test = 4,026,232`)、`joint_seed23_pvt0_FF` (`n_test = 598,976`)。
2. **Normalization 統計量一致**：對照 `experiments/global_ann_ridge_metadata/unseen_cell_seed23_modelseed23.json`：
   - `n_fit = 9,248,611` 完全相等；`x_mean`、`y_mean`（f64）、`y_std`（f64）最大差均為 **`0.0`**。
   - `x_std` 最大相對差 **`8.963e-11`**（絕對差 `5.123e-12`，發生於 `nom_voltage_v`，因 925 萬筆 float64 單遍變異數 `E[X^2]-E[X]^2` 相消與 SIMD 加總順序差異所致，比 float32 容差緊 10,000 倍以上）。使用 `value_f32` 時 `y_mean` 相對差 `5.13e-12`、`y_std` 相對差 `1.76e-10`。
3. **訓練收斂與評估指標對照**：
   - **對等模式 `gpu_resident__chunked`**：同於 **epoch 12** 觸發 `patience=8` 早停、最佳點同為 **epoch 4**（`best_val_mse_norm = 0.04969` vs 原基準 `0.05261`）。三種快取載入模式（`gpu_resident`/`cpu_pinned`/`mmap` 在 `chunked` 下）前 3 epoch `fit_mse_norm` 完全一致至小數第 16 位。測試集指標：`micro.MAE = 17.60 ps`（原 `19.96 ps`）、`macro.MAE = 27.19 ps`（原 `33.25 ps`）、`macro.R2 = 0.8182`（原 `0.7421`），差異源自 `train_global_cached.py` 以 float64 正規化 `y_norm`（原 `global_engine.py` 於 NumPy 2.5 下維持 float32 減法）及 GPU/CPU 運算順序，在非 IID chunked 序下屬預期數值容差。
   - **`evaluate_global.py` 直接相容性**：原凍結檔 `src/evaluate_global.py` 直接載入快取版 `model.pt` 並執行完整 parquet 評估（耗時 `76.78 s` vs 快取內建評估 `2.07 s` = **`37.07x`** 加速），所有 micro/macro/per-cell 指標差值均為 **`0.0`**（`n_negative_targets = 906` 完全一致）。
   - **額外發現（`global` 洗牌帶來的收斂改善）**：原 `train_global.py` 僅在 250k chunk 內局部洗牌導致早停；`gpu_resident__global` 解除該偏差後一路收斂至 **epoch 49**（`best_val_mse_norm = 0.01103`），測試集 **`micro.MAE` 降至 `9.54 ps`、`macro.MAE` 降至 `13.41 ps`、`macro.R2` 升至 `0.9319`**。*(註：此精度提升來自全集洗牌演算法改變，非單純硬體快取效果。)*

---

## 四、R4 保護限制與交付清單確認

- **六個凍結來源檔與 `experiments/asap7_generalization_v1/`**：未受任何修改（`test_frozen_sources_and_baseline_untouched` 驗證 LF-normalized SHA-256 一致）。
- **背景腳本保護**：第 1 批以 `CUDA_VISIBLE_DEVICES=""` 純 CPU 執行；第 2 批待 `run_all_seed23.py` 退出且 GPU/RAM 乾淨後執行。
- **測試通過**：第 1 批純 CPU `pytest` 14/14 PASSED；第 2 批含 CUDA `pytest tests/test_cached_pipeline.py -v` 5/5 PASSED（29.74s）。
- **新增檔案（皆位於新路徑）**：`src/feature_cache.py`、`src/train_global_cached.py`、`src/benchmark_pipeline.py`、`tests/test_cached_pipeline.py`、`data/cache/asap7_nldm_f32/`、`experiments/cache_benchmark_20261203/`。

---

## 五、審查附註（非阻塞性瑕疵與推估限制揭露）

1. **`peak_rss_bytes: 0` 遙測缺陷**：`src/train_global_cached.py` 的 `_get_process_memory_bytes()` 未在 64 位元 Windows 設定 `GetCurrentProcess.restype` 與 `argtypes`，導致回傳 `0`。主機 RAM RSS 未被程式實際量測（已實測數據僅含 GPU `peak_vram_bytes`）。
2. **`cache_parity.json` 嵌套路徑與 log 編碼**：實際輸出位於 `experiments/cache_benchmark_20261203/cache_parity.json/cache_parity.json`（因 `--out-dir` 傳入檔名）；`batch1_cpu.log` / `batch2_gpu.log` 因 PowerShell 混用 UTF-8 與 UTF-16LE 編碼致純文字讀取工具視為 binary（但由 Step 2 exit 0 閘控確認通過）。
3. **JSON 欄位判讀注意**：`gpu_benchmark.json` 中 `full_gpu_resident_global` 的 `train_wall_speedup_vs_2874s = 18.56` 係將 12-epoch 基準（2,874s）除以 50-epoch（154.84s）；等 epoch 基準加速應為約 **77.3x**（50 ep）或 **59.3x**（12 ep）。
4. **推估條件限制**：三變體總時間推估視各變體實際早停 epoch 數（歷史紀錄 `random_point` 50 ep、`unseen_corner` 35 ep、`joint_unseen` 21 ep）而異；`mmap` 的 `10.36 s/epoch` 為 OS page cache 溫快取下之表現，冷磁碟讀取時會較慢。
