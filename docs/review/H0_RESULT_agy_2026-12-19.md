# H0 計時試跑原始結果（2026-12-19）

> 依據 [`docs/review/H0_DESKTOP_TIMING_HANDOFF_2026-12-19.md`](H0_DESKTOP_TIMING_HANDOFF_2026-12-19.md) 於本機桌機（GTX 1070）依序執行 `H0-a` → `H0-b` → `H0-c` → `H0-d`，全程未修改任何程式碼、設定或超參數。所有輸出目錄與原始 log 留存於 `F:\nldm-ann-work\h0_2026-12-19\`。

---

## 1. 環境

- **Git 分支 / HEAD Commit**：`plan-v4` @ `3b27df74662bc65e40e34581e188e44411d9225a`（含 `6ecf8aebf0d2a43af4fa969303bf0697d8a97ba5`）
- **Python 環境**：`F:\ana\envs\nldm-v4\python.exe`（`torch 2.14.1+cu126`，CUDA `12.6`，`torch.cuda.is_available() == True`）
- **GPU / 驅動**：`NVIDIA GeForce GTX 1070`（`8192 MiB` VRAM），Driver `560.94`，CUDA `12.6`
- **CPU / 執行緒設定**：`AMD Ryzen 5 2600X Six-Core Processor`（6 核心 / 12 邏輯處理器）；每個 run 皆於執行前固定設定 `OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=4`
- **特徵快取**：目錄 `F:\nldm-ann-work\data\cache\plan_v4`，stem `features_79ae211cec38_cd58daca32de`
- **最大 `topology_type` 確認（以快取索引列數計）**：總列數 `5,978,980` 列中，`AO333` 與 `OA333` 並列最大（各 `740,880` 列；`E2_SLVT` 非 `SLVT` 切分各 `555,660` 列），故 `H0-c` 與 `H0-d` 皆使用 `AO333`（對照組 `INV` 總列數 `12,936`、`NAND2` 總列數 `14,112`）
- **共同參數（未變更）**：`--seed 11 --target-transform zscore --hidden-dims 128 128 64 --lr 1e-3 --weight-decay 1e-5 --micro-batch 1024 --epochs 3000 --patience 150 --device cuda`（未加 `--no-test`、未加 `--no-refit`）
- **`plan_v4_m2.py` 載入檢查**：執行 `python scripts/plan_v4_m2.py aggregate --help` 退出碼 `0`（輸出留存於 `F:\nldm-ann-work\h0_2026-12-19\m2_aggregate_help.log`），未對 H0 輸出執行 `aggregate`
- **每次執行前 `nvidia-smi` 其他程序佔用與基礎 VRAM**：
  - 4 次執行前皆無其他 CUDA 計算或 Python 訓練程序佔用 GPU；僅 Windows 桌面與常駐圖形介面程序（`dwm.exe`、`explorer.exe`、`msedge.exe`、`PotPlayerMini64.exe`、`Discord.exe`、`Spotify.exe`、`NVIDIA Share.exe` 等 `C+G` 程序，各程序顯存欄位皆顯示 `N/A`）
  - 執行前基礎已用 VRAM / `GPU-Util`：
    - `H0-a`（15:14:26）：`960 MiB / 8192 MiB`，`16%`
    - `H0-b`（15:15:15）：`932 MiB / 8192 MiB`，`17%`
    - `H0-c`（15:15:50）：`881 MiB / 8192 MiB`，`26%`
    - `H0-d`（15:18:12）：`875 MiB / 8192 MiB`，`11%`

---

## 2. 結果表

### 2.1 四個 Run 總覽（皆直接引用 `metrics.json`、`config.json` 與 `*_status.json` 原值）

| 欄位 | H0-a | H0-b | H0-c | H0-d |
|---|---|---|---|---|
| **manifest** | `E2_SLVT.json` | `E2_SLVT.json` | `E2_SLVT.json` | `E1_seed11_r50.json` |
| **`--types`** | `INV` | `NAND2` | `AO333` | `AO333` |
| **狀態 (`exit_code` / `timed_out`)** | `0` / `false` | `0` / `false` | `0` / `false` | `0` / `false` |
| **`n_train_rows`** | `6,468` | `7,056` | `370,440` | `338,800` |
| **`n_val_rows`** | `3,234` | `3,528` | `185,220` | `39,200` |
| **`n_test_rows`** | `3,234` | `3,528` | `185,220` | `362,880` |
| **`n_features` / `n_params`** | `56` / `32,129` | `56` / `32,129` | `56` / `32,129` | `57` / `32,257` |
| **Stage 1 `epochs_run`** | `165` | `191` | `154` | `1,452` |
| **Stage 1 `best_epoch`** | `15` | `41` | `4` | `1,302` |
| **Stage 1 `stage1_hit_epoch_cap`** | `false` | `false` | `false` | `false` |
| **Stage 1 `sec_per_epoch` (s)** | `0.040744` | `0.017882` | `0.653710` | `0.585562` |
| **Stage 1 `train_seconds` (s)** | `6.7228` | `3.4154` | `100.6713` | `850.2365` |
| **Stage 2 `refit.enabled`** | `true` | `true` | `true` | `false` |
| **Stage 2 `refit.epochs`** | `15` | `41` | `4` | — |
| **Stage 2 `refit.n_rows`** | `9,702` | `10,584` | `555,660` | — |
| **Stage 2 `refit.train_seconds` (s)** | `0.2828` | `0.8356` | `3.7648` | — |
| **`total_seconds` (s, `metrics.json`)** | `22.3558` | `8.0453` | `112.6978` | `878.8144` |
| **外層 `wall_seconds` (s, `status.json`)** | `29.7891` | `15.6154` | `120.4860` | `905.9684` |
| **`gpu_peak_vram_mib` (`bytes`)** | `28.62` (`30,014,464`) | `29.38` (`30,809,088`) | `167.40` (`175,535,616`) | `195.68` (`205,184,000`) |
| **非訓練耗時殘差 (s)\*** | `15.3502` | `3.7943` | `8.2617` | `28.5779` |
| **監控首次觀測 VRAM 跳升時刻 (`elapsed_sec`)** | `7.91` (`960→1065 MiB`) | `8.65` (`882→986 MiB`) | `8.06` (`881→1106 MiB`) | `29.55` (`875→957 MiB`), `32.67` (`1190 MiB`) |

\* 註：`非訓練耗時殘差 = total_seconds - train_seconds - refit.train_seconds`（涵蓋資料載入、正規化、推論評估、寫入 `test_pred.npz` / `model.pt` / JSON）。因 `plan_v4_train.py` 未印出 `[cache]` 或逐 epoch log，見第 4 節說明。

### 2.2 訓練期間 GPU 與 CPU 使用率取樣（各取 `*_monitor.csv` 早／中／後段 3 個樣本原值）

| Run（總取樣數 / 間隔） | 取樣點 (`elapsed_sec`) | `gpu_util_pct` (%) | `mem_util_pct` (%) | `mem_used_mib` / `8192` | `power_w` (W) | `temp_c` (°C) | `proc_cpu_pct_1core` (%) | `proc_cpu_pct_allcores` (%) | `proc_rss_mib` (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **H0-a**（9 筆 / ~3s） | `7.91` | `2` | `1` | `1065` | `37.22` | `45` | `58.88` | `4.91` | `1042.42` |
| **H0-a** | `17.34` | `0` | `2` | `1065` | `14.13` | `45` | `27.92` | `2.33` | `1097.63` |
| **H0-a** | `26.69` | `49` | `14` | `1087` | `16.74` | `45` | `82.02` | `6.83` | `1414.07` |
| **H0-b**（4 筆 / ~3–4s） | `4.31` | `4` | `4` | `882` | `13.15` | `44` | `88.54` | `7.38` | `516.05` |
| **H0-b** | `8.65` | `0` | `0` | `986` | `37.61` | `46` | `103.88` | `8.66` | `1100.85` |
| **H0-b** | `12.47` | `6` | `1` | `1038` | `40.70` | `48` | `81.27` | `6.77` | `1416.32` |
| **H0-c**（12 筆 / 3s→30s） | `11.19` | `25` | `4` | `1178` | `40.89` | `50` | `90.82` | `7.57` | `1790.84` |
| **H0-c** | `60.25` | `33` | `4` | `1187` | `34.97` | `51` | `99.35` | `8.28` | `1790.98` |
| **H0-c** | `90.36` | `31` | `4` | `1172` | `34.85` | `52` | `98.84` | `8.24` | `1790.98` |
| **H0-d**（39 筆 / 3s→30s） | `62.78` | `50` | `17` | `1170` | `19.88` | `53` | `99.12` | `8.26` | `3012.70` |
| **H0-d** | `454.26` | `34` | `4` | `1139` | `34.95` | `56` | `99.52` | `8.29` | `3012.70` |
| **H0-d** | `875.85` | `52` | `17` | `1126` | `20.82` | `56` | `99.87` | `8.32` | `3012.68` |

補充觀察值（來自 `H0-c_monitor.csv` 與 `H0-d_monitor.csv`）：
- `H0-c` 自 `14.33s` 至 `90.36s` 期間，`proc_cpu_pct_1core` 介於 `98.09%` – `100.94%`，`gpu_util_pct` 介於 `23%` – `33%`。
- `H0-d` 自 `13.94s` 至 `875.85s` 期間，`proc_cpu_pct_1core` 介於 `87.26%` – `100.39%`（訓練穩態 `62.78s` – `875.85s` 均在 `98.81%` – `100.12%`），`gpu_util_pct` 在訓練穩態期間（`62.78s` – `875.85s`）介於 `34%` – `57%`。

---

## 3. 異常

無。4 個 run 皆以 `exit_code=0`、`timed_out=false` 正常結束；4 組之 `stage1_hit_epoch_cap` 皆為 `false`；`*.stderr.log` 皆為空白，無 OOM、錯誤或 `[WARN]` 訊息。

---

## 4. 未做／無法判定

1. **啟動至第一個 epoch 的純資料載入時間（無法從 log 直接切分）**：
   - `src/plan_v4_train.py` 依規範未作任何修改；該腳本執行過程中不會輸出 `[cache]` 或逐 epoch log，僅在完成所有階段後印出單行 `[DONE]` 並寫入 `metrics.json`。
   - 因此無法從 stdout log 精確讀取「第一個 `[cache]` 至第一個 epoch」的間隔；本報告改列 `metrics.json` 之 `total_seconds - train_seconds - refit.train_seconds`（涵蓋載入、前處理、推論與存檔總時間）及 `*_monitor.csv` 首次觀測到顯卡 VRAM 升起之 `elapsed_sec` 作為實測佐證。
2. **整機系統 CPU 使用率 (`sys_cpu_pct`)**：
   - 監控包裝腳本透過 `Win32_Processor.LoadPercentage` 查詢系統總 CPU 使用率時，4 個 run 所有取樣列皆回傳 `0`，故無法提供整機系統 CPU 百分比，僅能以 Python 訓練程序實測之 `proc_cpu_pct_1core` 與 `proc_cpu_pct_allcores` 反映 CPU 單執行緒負載狀況。
3. **`plan_v4_m2.py aggregate` 實際計分執行**：
   - 依手冊第 3 節規定僅執行 `python scripts/plan_v4_m2.py aggregate --help` 確認可載入，未對 H0 單 type 輸出執行 `aggregate`。
