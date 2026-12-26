# NLDM-ANN 專案接力指南 (AGY Handoff)

## 最新接續點：M2-10 選參（`C4` 4/4 勝出）、`mlp_l1_tuned`（1,720 模型）與 S16 `mlp_l1_min500`（1,720 模型）完工並通過 1,406 Runs GO 驗證（2026-12-26）

- **Git 分支 / 來源 Commit**：`plan-v4`；`2e9fb35`（S16 規則與預設關閉實作）→ **`40663e6`**（新增 `plan_v4_m2.py select` 與 8 項測試，`90 passed`）；本次 M2-10（448）、`mlp_l1_tuned`（1,720）與 S16 重訓部分（321，其餘 1,399 複用自 `mlp_l1_tuned`）之 `git_commit` 全數一致為 `40663e647f7c9008f0935f3235d961454967faf9`。零修改凍結檔與 manifests，**尚未啟動 `REF-T3`**（待確認殘差與特徵規格）。
- **GO 驗證結果**：**`M1 SUMMARY PASS`**（`mlp_l1_tuned` 與 `mlp_l1_min500` 各 `20/20` 組、`primary` 皆為 `163` cells；`plan_v4_m1.py summary` 重算 **`1,406` runs** 全數吻合、`clipped_predictions = 0`、`problems = []`、`failures.jsonl` 不存在）。註：因桌機當下可用虛擬記憶體僅 `5.65 GB`，`aggregate`/`summary` 係透過 repo 外暫存腳本以位元等價的 `categorize=False` 分塊雜湊避開 `StringHashTable` `MemoryError`（零修改 repo 程式）。
- **上限與訓練量稽核**：M2-10（448）、`mlp_l1_tuned`（1,720）、`mlp_l1_min500`（1,720）之 `stage1_hit_epoch_cap` **全數為 `0`**（E1 既有 9 個 capped runs 不變）。`mlp_l1_min500` 查核：`reused=1399`、`retrained=321`、`bad_floor=0`、`bad_sha=0`、`missing=0`、`bad_metrics=0`。

### M2-10 驗證集選參結果（`--no-test`，448 runs，8 代表 types × 2 驗證 VT 等權）

| 外層折（Held-out VT） | `C0` (`1e-3`) | 最佳候選 | 相對改善 | 選定 | `C1` (`64-64`) | `C2` (`256-256-128`) | `C3` (`3e-4`) | `C5` (`wd=1e-3`) | `C6` (`256/3e-4/1e-3`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `E2_LVT`（ref `RVT`） | `10.5017` | **`C4`** (`9.3632`) | **`+10.84%`** | **`C4`** | `10.1674` | `10.2535` | `11.4456` | `10.4163` | `10.3890` |
| `E2_RVT`（ref `LVT`） | `15.2770` | **`C4`** (`13.1378`) | **`+14.00%`** | **`C4`** | `15.2308` | `14.4682` | `16.6332` | `15.0974` | `15.0193` |
| `E2_SLVT`（ref `RVT`） | `9.6198` | **`C4`** (`8.4371`) | **`+12.29%`** | **`C4`** | `8.4901` | `8.8490` | `10.5053` | `9.7387` | `9.0412` |
| `E2_SRAM`（ref `RVT`） | `4.3892` | **`C4`** (`3.6614`) | **`+16.58%`** | **`C4`** | `3.7532` | `3.9962` | `4.8478` | `4.3854` | `4.5650` |

- **`C4`（`128-128-64, lr=3e-3, wd=1e-5`）在 4/4 折及 8/8 驗證 VT 上一致優於 `C0`**。註：`lr=3e-3` 位於鎖定候選網格上界，依規則不追加候選，列為論文限制。

### E2 `primary`（163 cells）— 驗證 VT 等權（`1:1`）正式對照

| Regime | Method（層級） | Macro MAE (ps) | Micro MAE (ps) | P90RE (%) | P99RE (%) | Macro R² |
|---|---|---:|---:|---:|---:|---:|
| 內插 (`LVT`/`RVT`) | `vt_ratio`（Tier 3：有 ref＋4 校準） | 3.4725 | 3.2690 | 13.55 | 52.14 | 0.9937 |
| 內插 (`LVT`/`RVT`) | `mlp_l1`（Tier 1，S3/S7 調參前） | 3.7129 | 2.5642 | 15.59 | 35.70 | 0.9882 |
| 內插 (`LVT`/`RVT`) | `mlp_l1_tuned`（Tier 1，C4/S7 正式主列） | 3.8356 | 2.9715 | 17.48 | 41.51 | 0.9875 |
| 內插 (`LVT`/`RVT`) | **`mlp_l1_min500`**（Tier 1，C4＋S16 附列*） | **2.7650** | 2.9093 | **10.50** | **22.96** | **0.9964** |
| 內插 (`LVT`/`RVT`) | `ridge_plus_A`（Tier 2：有 ref、零校準） | 4.1826 | 4.1097 | 11.99 | 34.82 | 0.9906 |
| 內插 (`LVT`/`RVT`) | `ridge_log_quad`（Tier 1：無 ref） | 8.5193 | 7.8106 | 23.57 | 45.31 | 0.9548 |
| 外插 (`SLVT`/`SRAM`) | `vt_ratio`（Tier 3：有 ref＋4 校準） | 5.8365 | 6.1809 | 21.01 | 126.95 | 0.9823 |
| 外插 (`SLVT`/`SRAM`) | `mlp_l1`（Tier 1，S3/S7 調參前） | 6.8168 | 6.2137 | 25.25 | 63.92 | 0.9816 |
| 外插 (`SLVT`/`SRAM`) | `mlp_l1_tuned`（Tier 1，C4/S7 正式主列） | 6.6526 | 6.4531 | 24.36 | 63.68 | 0.9820 |
| 外插 (`SLVT`/`SRAM`) | **`mlp_l1_min500`**（Tier 1，C4＋S16 附列*） | **6.3502** | 6.4355 | 22.42 | **57.99** | **0.9847** |
| 外插 (`SLVT`/`SRAM`) | `ridge_plus_A`（Tier 2：有 ref、零校準） | 11.3240 | 11.3267 | 27.45 | 88.12 | 0.9501 |
| 外插 (`SLVT`/`SRAM`) | `ridge_log_quad`（Tier 1：無 ref） | 13.6431 | 13.1552 | 32.83 | 107.83 | 0.9135 |

- **\*S16 揭露**：`mlp_l1_min500` 依 `EXPERIMENT_PLAN.md` S16 為看過 M2-05 L1 MLP test 結果後才提出之補充規則（門檻 500 由訓練誤差轉折決定，論文須註明，不取代主表 S7 列）。
- **四折等權 Macro MAE（P99RE / R²）**：
  - `mlp_l1_tuned`：`LVT 3.7710`（`58.68%` / `0.9839`）｜`RVT 3.9001`（`24.34%` / `0.9912`）｜`SLVT 4.7280`（`102.82%` / `0.9828`）｜`SRAM 8.5772`（`24.53%` / `0.9812`）
  - `mlp_l1_min500`：`LVT 2.3696`（`27.37%` / `0.9970`）｜`RVT 3.1604`（`18.56%` / `0.9957`）｜`SLVT 4.3928`（`92.26%` / `0.9862`）｜`SRAM 8.3076`（`23.72%` / `0.9832`）
- **3:2 seed 加權（`summary.md` 主表，註：SD 混合 seed 與驗證 VT 變異，不可與 Ridge SD 並列）**：
  - `mlp_l1`：內插 `3.7988 ± 1.3468`｜外插 `6.8802 ± 0.6541`
  - `mlp_l1_tuned`：內插 `3.8794 ± 1.2454`｜外插 `6.6783 ± 0.4240`（`E2_LVT_s37 = 8.4072` 仍受小 type 早停影響）
  - `mlp_l1_min500`：內插 **`2.7486 ± 0.1445`**｜外插 **`6.3594 ± 0.1456`**（SD 大幅收斂；`E2_LVT_s37` 由 `8.4072` 降至 `2.3594 ps`）
- **§4 結果情境判讀（`NEXT_STEPS_2026-12-22.md` §4）**：
  - **正式主列 `mlp_l1_tuned`（S7）**：內插 `3.8356 ps`（`3.82–4.18`）、外插 `6.6526 ps`（`6.42–11.32`）皆落**情境 B**（外插勝 `ridge_plus_A` `4.67 ps > SD 0.4240`；內插與 `ridge_plus_A` 差 `0.35 ps < SD 1.2454`）。
  - **S16 附列 `mlp_l1_min500`**：內插 `2.7650 ps ≤ 3.82`、外插 `6.3502 ps ≤ 6.42` 皆落**情境 A**（資訊層級不同於 Tier 3 `vt_ratio`，不可寫為同層級「持平／勝出」）。

- **本次同步檔案（單檔皆 `< 5 MB`，SHA-256 核對通過）**：
  - `experiments/plan_v4/m1/m2_10_selection.json`
  - `experiments/plan_v4/m1/mlp_l1_tuned/{E2.jsonl,E2_per_cell.csv,per_type_metrics.csv}`
  - `experiments/plan_v4/m1/mlp_l1_min500/{E2.jsonl,E2_per_cell.csv,per_type_metrics.csv}`
  - `experiments/plan_v4/m1/summary.{json,md}`（`runs_rechecked = 1406`）
  - `experiments/plan_v4/m1/logs/{m2_step6_m2_10.log,m2_step7_tuned.log,m2_s16_min500.log}`

### 下一步（待使用者確認 `REF-T3` 規格後啟動步驟 8）

1. 確認 `REF-T3`（Tier 3：有 reference＋4 顆校準 cell，依 S16 從一開始採 `min_refit_updates=500`）三項尚未鎖定規格：
   - (1) 殘差目標定義：建議線性 ps 差 `r = y − k_vt × y_ref` 搭 `zscore`（避開負 delay／近零奇異點），或 `signed_log` 差；
   - (2) 輸入特徵：建議既有 E2 特徵＋`log(k_vt)`（**不**放 `y_ref`）；
   - (3) `y_ref=NaN` 與 4 顆校準 cell 列處置（訓練／驗證剔除、`.npz` 設 `NaN`，並同步擴充 `plan_v4_m1.py` 的 `required_scopes("ref_t3", "E2")` 與 `_calibration_cells()`）。
2. 規格鎖定並附竄改測試通過後，執行 `REF-T3`（E2 4 折 × 5 seeds × 86 types = 1,720 runs）與 `M5-01` 誤差分析。

---

## 歷史接續點：Plan v4 M2 主線（M2-02 E1 ＋ M2-05 E2 L1 MLP，全量 2,150 個模型）完工並通過 1,366 Runs GO 驗證（2026-12-24）

- **Git 分支 / 來源 Commit**：`plan-v4`（2,150 份 `config.json` 之 `git_commit` 全數一致為 `4f78cf8aa7ec7d1f79247bc600728ae15a89bf2a`，零修改程式碼、凍結檔與 manifests；本次僅同步 M2 正式結果與本 `HANDOFF.md` 推至 `origin/plan-v4`，未啟動 `M2-10`）。
- **硬體 / Python 環境**：`F:\ana\envs\nldm-v4\python.exe`（conda `nldm-v4`，GTX 1070 8GB；快取位於 `F:\nldm-ann-work\data\cache\plan_v4`，stem `features_79ae211cec38_cd58daca32de`；原始模型與 `.npz` 留存 `F:\nldm-ann-work\runs\mlp_l1\` 與 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\`，不進 git）。
- **GO 驗證結果**：**`M1 SUMMARY PASS`**（`plan_v4_m2.py aggregate --exp E1 E2 --require-complete` 通過 `25/25` 組、`E1.jsonl = 5`、`E2.jsonl = 20` 且 `primary` 皆為 `163` cells；`plan_v4_m1.py summary` 重算 **`1,366` runs** 全數吻合、`clipped_predictions = 0`、`problems = []`、`bad_commit = 0`、`failures.jsonl` 不存在）。
- **訓練耗時與上限統計**：2,150 份 `metrics.json` `total_seconds` 加總原始 `38.88 h`（扣除 `E2_RVT/s71/OAI322` 跨夜 Windows 待機 ~`10.79 h` 後，實際 GPU 運算約 **`28.09 h`**）。觸及 3,000 epochs 上限共 **`9 / 2,150`**（全數位於 **E1**，**E2 為 `0`**）：`E1_seed11_r50/s11/AO22`（`best_epoch=2999`）、`E1_seed23_r50/s23/AO222`（`2958`）、`E1_seed37_r50/s37/{AO22(2904), AO222(2973), MAJ(2941), OA222(2902)}`、`E1_seed71_r50/s71/{AO22(2996), OAI22(2917), OAI32(2997)}`。
- **本次同步檔案（單檔皆 `< 5 MB`，供筆電端分析）**：
  - `experiments/plan_v4/m1/mlp_l1/{E1.jsonl,E1_per_cell.csv,E2.jsonl,E2_per_cell.csv,per_type_metrics.csv}`（2,150 列逐 type 訓練/驗證/測試明細）
  - `experiments/plan_v4/m1/summary.{json,md}`（已含 `mlp_l1` ＋ 全量 M1 基準，保留 `runs_rechecked = 1366`）
  - `experiments/plan_v4/m1/logs/{m2_step1_seed11.log,m2_step3_all_seeds.log,m2_batch_log.jsonl}`
  - 註：2026-12-23 之 16/20 階段性快照保留於獨立分支 `origin/m2-partial-20261223`（`9838073`）。

### M2 L1 MLP（調參前，Tier 1 無 reference、零校準）正式 5-Seed 成績摘要

#### E2 `primary`（163 cells）— 驗證 VT 等權（`1:1`）

| Regime | Method | Macro MAE (ps) | Micro MAE (ps) | P90RE (%) | P99RE (%) | Macro R² |
|---|---|---:|---:|---:|---:|---:|
| 內插 (`LVT`/`RVT`) | `vt_ratio`（有 ref＋4 校準） | 3.4725 | 3.2690 | 13.55 | 52.14 | 0.9937 |
| 內插 (`LVT`/`RVT`) | **`mlp_l1`**（無 ref） | **3.7129** | **2.5642** | 15.59 | **35.70** | **0.9882** |
| 內插 (`LVT`/`RVT`) | `ridge_plus_A`（有 ref、零校準） | 4.1826 | 4.1097 | 11.99 | 34.82 | 0.9906 |
| 內插 (`LVT`/`RVT`) | `ridge_log_quad`（無 ref） | 8.5193 | 7.8106 | 23.57 | 45.31 | 0.9548 |
| 外插 (`SLVT`/`SRAM`) | `vt_ratio`（有 ref＋4 校準） | 5.8365 | 6.1809 | 21.01 | 126.95 | 0.9823 |
| 外插 (`SLVT`/`SRAM`) | **`mlp_l1`**（無 ref） | **6.8168** | **6.2137** | 25.25 | **63.92** | **0.9816** |
| 外插 (`SLVT`/`SRAM`) | `ridge_plus_A`（有 ref、零校準） | 11.3240 | 11.3267 | 27.45 | 88.12 | 0.9501 |
| 外插 (`SLVT`/`SRAM`) | `ridge_log_quad`（無 ref） | 13.6431 | 13.1552 | 32.83 | 107.83 | 0.9135 |

- **四折等權 `mlp_l1`（Macro MAE / P99RE / R²）**：`LVT` `3.5823` / `48.28%` / `0.9843`｜`RVT` **`3.8436`** / **`23.12%`** / `0.9922`｜`SLVT` **`4.6195`** / **`101.42%`** / **`0.9837`**（優於 `vt_ratio` `5.1211`）｜`SRAM` `9.0141` / **`26.41%`** / `0.9795`。
- **3:2 Seed 加權（`summary.md` 主表）**：內插 `3.7988 ± 1.3468 ps`（Micro `2.5837`、P99RE `37.48%`、R² `0.9872`）；外插 `6.8802 ± 0.6541 ps`（Micro `6.2201`、P99RE `64.12%`、R² `0.9811`）。註：`macro_MAE_sd` 混合了 seed 與驗證 VT 兩種變異，不可與 Ridge SD 並列比較；其中 `E2_LVT_s37 = 8.2575 ps` 拉高內插變異。
- **E1（5 seeds）**：`all` Macro **`1.0405 ± 0.0319 ps`**（Micro **`0.3364`**、P90RE `4.21%`、P99RE `12.01%`、R² **`0.9994`**，優於 `lgbm` `1.2116 ± 0.0228 ps` 與 `lut_linear` `1.9758 ps`）；`l0_tables` Macro **`0.9910 ± 0.0246 ps`**（Micro `1.0278`、P99RE `9.16%`、R² `0.9993`，優於 `lgbm` `1.1652 ps`）。

### 下一步（待筆電端分析後確認）

1. 筆電端拉取本次 commit，檢視完整 5-seed `mlp_l1` 結果與 `per_type_metrics.csv`（含 `E2_LVT_s37` 早停行為、`SRAM` / `SLVT` 誤差結構），並完成 `M2-10` 選參彙整腳本與 `REF-T3` 實作。
2. 桌機端待確認後 `git pull` 並依 [`docs/experiment-plan/NEXT_STEPS_2026-12-22.md`](docs/experiment-plan/NEXT_STEPS_2026-12-22.md) 啟動步驟 6 **`M2-10`**（`--no-test`，448 runs）與後續 **`REF-T3`**。

---

## 歷史接續點：Plan v4 M1（M1-01 ~ M1-06，含鎖定版 M1-05 `ridge_plus_A`）全數完工並通過 1,341 Runs GO 驗證；Fable 46/46 桌機驗證報告入庫（2026-12-18 23:45）

- **Git 分支 / Commit**：`plan-v4`（基線 `d3cf633`，零修改任何程式碼與凍結檔；本輪 M1-06 `ref_copy`、鎖定版 M1-05 `ridge_plus_A`、`summary.{json,md}`、`ridge_plus_val_only.json`、`docs/review/FABLE_REVIEW_VERIFY_RESULT_agy_2026-12-18.md` 與本 `HANDOFF.md` 已同步入庫並推至 `origin/plan-v4`）。
- **硬體 / Python 環境**：`F:\ana\envs\nldm-v4\python.exe`（conda `nldm-v4`，GTX 1070 8GB，Ryzen 5 2600X，Windows 32 GB RAM；快取位於 `F:\nldm-ann-work\data\cache\plan_v4`）。
- **GO 驗證結果**：**`M1 SUMMARY PASS`**（**`1,341` runs** 全數由 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\` 已存 `.npz` 預測檔重算 MAE 吻合、無非有限值、**`clipped_predictions = 0`**、所有提交單檔 `< 5 MB`）。

### 本輪已完成成果總覽

1. **桌機全套 `pytest`（PASS）**：
   - `plan_v4` 5 個測試檔（`test_plan_v4_{m1,metrics,train,w1,w2}.py`）：**`101 passed in 533.00s`**（`bf8247b` 88 ＋ `8912150` refcopy 2 ＋ `d3cf633` ridgeplus 11 = 101）。
   - `tests/test_cached_pipeline.py`：**`5 passed in 57.66s`**（含 6 個凍結檔檢查 `test_frozen_sources_and_baseline_untouched` `1 passed`）。
2. **M1-06 `ref_copy`（Tier 2 下限 `k=1` 照抄 reference VT，4/4 折完工）**：
   - 耗時 `118s`，`peak_rss=3.89GB`，已同步至 `experiments/plan_v4/m1/ref_copy/`（預測檔在 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\ref_copy\`）。
   - `primary` Macro MAE：內插 **`19.2336 ps`**（R² `0.8622`）｜外插 **`29.2138 ps`**（R² `0.6403`，P99RE `203.18%`）。
3. **M1-05 `ridge_plus_A`（LIBMixer 式 Ridge+，先 `--val-only` 比較 A/B/C、由使用者鎖定變體 A 後開 `--open-test`）**：
   - **驗證階段（`--val-only --variant A B C`，留存於 `experiments/plan_v4/m1/ridge_plus_val_only.json`）**：688 組耗時 `2768s`、`peak_rss=8.49GB`，4 折等權 `val_macro_MAE`：`ref_copy_k1` `26.7258` ｜ **`A`（純殘差）`9.3911`** ｜ `B`（純輸入）`9.8906` ｜ **`C`（兩者）`9.4008`** ps（實證增益確實來自殘差連接，且 A 最貼合 LIBMixer §4.1.3 原文並於驗證微幅領先，使用者鎖定 **變體 A**）。
   - **正式測試（`--open-test --variant A`，20/20 runs 完工）**：4 執行緒續跑段 `1754s`、`peak_rss=9.34GB`（註：未限執行緒時 OpenBLAS 12 執行緒競爭會慢 6–8 倍，後續 CPU 密集矩陣腳本建議固定 `OMP/MKL/OPENBLAS_NUM_THREADS=4`），已同步至 `experiments/plan_v4/m1/ridge_plus_A/`（預測檔在 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\ridge_plus_A\`）。
   - `primary` 正式成績：
     - **內插**：Macro MAE **`4.1834`（等權 `4.1826`）ps**、Micro MAE `4.1065 ps`、P99RE **`34.74%`**（全基準最低！）、Macro R² **`0.9906`**（`LVT 4.3765`、`RVT 3.9887` ps）。
     - **外插**：Macro MAE **`11.2816`（等權 `11.3240`）ps**、Micro MAE `11.3001 ps`、P99RE **`87.31%`**（全基準最低！）、Macro R² **`0.9503`**（`SLVT 6.5272`、`SRAM 16.1209` ps）。
4. **`docs/review/AGY_VERIFY_FABLE_REVIEW_2026-12-17.md` 桌機驗證（46 / 46 細項 100% 完工並入庫）**：
   - 完整報告已同步至 [`docs/review/FABLE_REVIEW_VERIFY_RESULT_agy_2026-12-18.md`](docs/review/FABLE_REVIEW_VERIFY_RESULT_agy_2026-12-18.md)（F 槽備份：`F:\nldm-ann-work\verify_2026-12-17\AGY_PARALLEL_REPORT_2026-12-18.md`）。
   - 最終統計：**27 PASS / 6 FAIL / 13 待確認**（第一節 `V-X1..V-X9` **9/9 全數 PASS**；6 FAIL 為 `V-F1`、`V-D2`、`V-D6`、`V-L4`、`V-L5/B8`、`V-L5/B9`；13 待確認全為桌機無筆電 `.gitignore` PDF／`reports/`）。

### E2 跨 VT 主表全量基準對照（`primary` scope，Macro MAE 單位 ps）

| Tier | Method | 內插 MAE (3:2 / 等權) | 外插 MAE (3:2 / 等權) | 內插 P99RE (%) | 外插 P99RE (%) | 內插 R² | 外插 R² |
|---|---|---:|---:|---:|---:|---:|---:|
| Tier 1 (無 ref) | `ridge_log_quad` | 8.4929 / 8.5193 | 13.6442 / 13.6431 | 45.26 | 108.01 | 0.9553 | 0.9134 |
| Tier 1 (無 ref) | `ridge_log_linear` | 15.2139 / 15.2157 | 19.3107 / 19.3154 | 63.08 | 118.25 | 0.8786 | 0.8291 |
| Tier 1 (無 ref) | `lgbm` | 19.2347 / 19.2349 | 21.0183 / 21.3686 | 76.90 | 98.06 | 0.8621 | 0.8674 |
| Tier 2 (有 ref, 零校準) | `ref_copy` (`k=1`) | 19.2336 | 29.2138 | 77.57 | 203.18 | 0.8622 | 0.6403 |
| Tier 2 (有 ref, 零校準) | **`ridge_plus_A`** | **4.1834 / 4.1826** | **11.2816 / 11.3240** | **34.74** | **87.31** | **0.9906** | **0.9503** |
| Tier 3 (有 ref + 4 校準) | `vt_ratio` | **3.4725** | **5.8365** | 52.14 | 126.95 | 0.9937 | 0.9823 |

### 下一步（待筆電端審閱後推進 M2）

1. 筆電端檢閱 [`docs/review/FABLE_REVIEW_VERIFY_RESULT_agy_2026-12-18.md`](docs/review/FABLE_REVIEW_VERIFY_RESULT_agy_2026-12-18.md) 修正 6 條 FAIL（`V-F1` 跨 scope 數字、`V-D2`/`V-D6` 計畫與 Tracker 同步更新 M1-05/M1-06 為 `DONE`、`V-L4`/`B8`/`B9` 書目更正）並敲定 S3 與第六節剩餘待決項。
2. 實作 **M2-00（MLP 測試預測彙總器）**，隨後於本台 GTX 1070 桌機進行 **H0 計時試跑（含最大 type `AO333`/`OA333` 與兩段式 refit）**，正式啟動 **M2-02（E1）與 M2-05（E2）L1 MLP 主線**。
3. **避坑提醒**：`git pull`/`push` 務必使用 `"C:\Program Files\Git\cmd\git.exe"`；CPU 密集線性代數任務請設 `OMP/MKL/OPENBLAS_NUM_THREADS=4`；嚴守 6 個凍結檔與大檔不進 git 規範。

---

## 歷史接續點：Plan v4 M1（M1-01 ~ M1-04 Baselines）100% 完工並通過 GO 驗證（2026-12-11 01:07）

- **Git 分支 / Commit**：`plan-v4` @ `7518440`（`exp(plan-v4): M1 baselines (LUT, Ridge-log, LightGBM, ratio scaling)`，全程在 F 槽執行、零修改程式碼，已同步並推至 `origin/plan-v4`）
- **執行手冊與總表**：[PLAN_v4_M1_RUNBOOK_2026-12-05.md](docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md)、[summary.md](experiments/plan_v4/m1/summary.md)、[summary.json](experiments/plan_v4/m1/summary.json)、[M1 基準分析與詳細數值報告](docs/RESULTS_PLAN_v4_M1_BASELINES_ANALYSIS_2026-12-11.md)
- **Python / 硬體環境**：`F:\ana\envs\nldm-v4\python.exe`（conda `nldm-v4`，GTX 1070 8GB，Ryzen 5 2600X，Windows 32 GB RAM）
- **GO 驗證結果**：**`M1 SUMMARY PASS`**（1,317 個 runs 全數由已存 `.npz` 預測檔重算 MAE 吻合、無非有限值、**`clipped_predictions = 0`**、所有提交單檔 ≤ `2.11 MB` `< 5 MB`）。
- **F 槽重要產物留存（請勿刪除，後續 M2 配對檢定與訓練沿用）**：
  - 特徵快取：`F:\nldm-ann-work\data\cache\plan_v4`（`features_79ae211cec38_cd58daca32de*`，SHA-256 & `matrix_sha256` 已驗證）
  - M1 測試預測檔（`.npz` 與逐 cell 表，未進 git，供 M2 配對 bootstrap 檢定使用）：**`F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\`**
  - F 槽鏡像輸出與接力檔：`F:\nldm-ann-work\m1\`、`F:\nldm-ann-work\HANDOFF_M1_LIVE.md`

### M1 階段完成總覽

| 階段 | 內容 | 狀態 | 實測耗時 / `peak_rss` / 驗證結果 |
|---|---|---|---|
| `M1-S0` | 環境、`lightgbm==4.6.0`、`psutil`、`pytest` | **DONE** | 63 passed (`190.15s`) |
| `M1-S1` | 小規模 Smoke（Ridge / LightGBM / LUT） | **DONE** | F 槽全 PASS：Ridge `464s`/`8.31GB`、LightGBM `2034s`/`4.72GB`、LUT `1008s`/`4.44GB`（未 commit `m1_smoke/`） |
| `M1-S2` | M1-01 LUT（E1 × 5 seeds） | **DONE** | `4467s`（1h14m），`peak_rss=4.62GB`；`lut_linear` / `lut_linear_logaxes` 各 5/5 |
| `M1-S3` | M1-04 Ratio Scaling（VT + Size） | **DONE** | `244s`（4m），`peak_rss=3.88GB`；`size_ratio` 76 folds `min_size_match_rate=1.0`、`vt_ratio` 4×24 組 `match_rate=1.0` |
| `M1-S4` | M1-02 Ridge-log（E1 / E2 / E3） | **DONE** | 續跑段 `5342s`（含暫停前合計 ~1h49m），`peak_rss=9.74GB`；`ridge_log_{quad,linear}` 各 E1=5 / E2=20 / E3=380 |
| `M1-S5a` | M1-03 LightGBM `--exp E3` | **DONE** | `13137s`（3h39m），`peak_rss=4.60GB`；380/380 |
| `M1-S5b` | M1-03 LightGBM `--exp E1` | **DONE** | 前 4 組 `18354s` + 續跑 `seed 71` `4636s`（合計 ~6h23m），`peak_rss=5.17GB`；5/5 |
| `M1-S5c` | M1-03 LightGBM `--exp E2` | **DONE** | `15420s`（4h17m），`peak_rss=5.73GB`；20/20 |
| `M1-S6` | Summary、GO 檢查、同步 repo、commit & push | **DONE** | `705s`（11m45s）；**`M1 SUMMARY PASS`**（1,317 runs 重算通過，0 clipped），已 commit @ `7518440` |

### M1 核心基準成果摘要（Macro MAE, ps；詳見 `experiments/plan_v4/m1/summary.md`）

- **E1 (`all`)**：`lgbm` **1.2116**｜`lut_linear` **1.9758**｜`ridge_log_quad` **9.6561**｜`lut_linear_logaxes` 10.0147｜`ridge_log_linear` 16.8005
- **E2 (`primary`) — 內插 / 外插**：`vt_ratio`（有 reference）**3.4725 / 5.8365**｜`ridge_log_quad`（無 reference）**8.4929 / 13.6442**｜`ridge_log_linear` 15.2139 / 19.3107｜`lgbm` 19.2347 / 21.0183
- **E3 (`size_matched`) — 內插 / 外插**：`lgbm` **11.2765 / 22.4239**｜`size_ratio` **12.8108 / 25.4635**｜`ridge_log_quad` 14.0646 / 29.5451｜`ridge_log_linear` 16.5545 / 27.5913

- **下一步（待使用者指示）**：
  - `M1-05`（Ridge+）：定義（LIBMixer reference residual vs v4 加特徵版）待指導教授確認後另行補跑。
  - 進入 **M2（L0 / L1 / L2 GPU-resident MLP 主線）**：留在這台 GTX 1070 8GB 桌機並繼續透過 `--cache-dir F:\nldm-ann-work\data\cache\plan_v4` 在 F 槽執行（避開 C 槽 SSD I/O 異常；同時建議留意 C 槽剩餘空間並備份重要資料）。

---

## 歷史接續點：Plan v4 M0 + S12 全數完工，待進入 M1（2026-12-05 21:20）

- **Git 分支 / Commit**：`plan-v4` @ `f969682`（S12 完工，已 push 至 `origin/plan-v4`）
- **相關文件**：[PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md](docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md)、[EXPERIMENT_PLAN.md](docs/experiment-plan/EXPERIMENT_PLAN.md)、[EXPERIMENT_TRACKER.md](docs/experiment-plan/EXPERIMENT_TRACKER.md)
- **Python / 硬體環境**：`F:\ana\envs\nldm-v4\python.exe`（conda `nldm-v4`，GTX 1070 8GB，Windows 32 GB RAM）
- **已完成（M0-01 ~ M0-04 + S12）**：
  - **M0-01 / M0-02**（`878681a`, `65dc6c1`）：特徵衝突數 0（5,978,980 列），快取 stem `features_79ae211cec38_cd58daca32de`，137 份 manifests 含 validation 欄位，`|y| < 1 ps` 門檻鎖定（1,402 / 5,978,980 列，0.0234%）。
  - **M0-04**（`d05a8fe`）：`src/plan_v4_train.py` 上線，GTX 1070 tiny overfit PASS（`INV` 2,000 rows × 3,000 epochs，train micro $R^2$ = 0.999898，MAE = 0.6209 ps，peak VRAM = 22.66 MiB）。
  - **M0-03r**（`8a74374`）：15/15 runs 全數收斂（validation only，973.92 s），正式鎖定 target transform 為 **`zscore`**（5-type mean val macro MAE **1.4389 ps** vs `shifted_log` 1.5942 / `signed_log` 1.6456，差距 10.79% ≥ 2%；見 [M0-03r/summary.md](experiments/plan_v4/m0/M0-03r/summary.md)）。
  - **M1 前置規格鎖定**（`d5a9277`）：L0 改為 86 types × 4 = 344 張分層抽樣；E2 校準 cell 鎖定於 [E2_calibration_cells.json](experiments/plan_v4/E2_calibration_cells.json)（`INVxp33`、`NAND2xp33`、`AOI21xp33`、`OAI21xp33` 及 3 組敏感度）；Ridge-log / Ridge+ 採用 `signed_log`。
  - **S12**（`f969682`）：完成 344 張 L0 抽樣與驗證（首次因可用虛擬記憶體 8.43 GB 觸發 `ArrowMemoryError`，已依規則 5 紀錄於 [FAILED_S12.md](experiments/plan_v4/m0/FAILED_S12.md) @ `2eca9a0`；釋放記憶體至 14.36 GB RAM / 17.91 GB 虛擬記憶體後重跑 PASS）：
    - `pytest tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py -q`：44 passed in 6.71s
    - [S12_only_l0.log](experiments/plan_v4/m0/logs/S12_only_l0.log)：`[L0] 344 tables {'AO': 112, 'INVBUF': 44, 'OA': 100, 'SIMPLE': 88} corners {'FF': 115, 'SS': 114, 'TT': 115}`
    - 平衡驗證：`344 86 True True True {'TT': 115, 'FF': 115, 'SS': 114}`
    - [S12_preflight.log](experiments/plan_v4/m0/logs/S12_preflight.log)：`dataset` / `manifests` / `cache` / `cuda` 四項全 PASS（[preflight_DESKTOP-0P2BF8K.json](experiments/plan_v4/preflight_DESKTOP-0P2BF8K.json)）
    - [manifest_index.json](experiments/plan_v4/manifests/manifest_index.json) 僅更新 `L0_table_sample`（SHA-256 `9a159be64ce8f007a9b0c491b344d5f3714c507e653db7aadc83a5e4153004d3`），137 份 manifests 與特徵快取未動。
- **本機操作注意事項**：
  - **Git Push 避坑**：PATH 首位的 `F:\vendor\git-for-windows\cmd\git.exe` 使用 `credential.helper = helper-selector` 會在非互動終端卡住；`git pull` / `git push` 請改用 `C:\Program Files\Git\cmd\git.exe`（使用 `credential.helper = manager`）。
  - **記憶體注意**：載入完整 parquet（~6–8 GB RAM）前先關閉 Edge 等高佔用程式，維持可用虛擬記憶體 ≥ 15 GB。
  - **嚴守規範**：不可修改 6 個凍結檔、不可 commit parquet / `data/cache/` / `.pt` / `asap7_nldm.metadata.json`、超參數僅看 validation 決定、log 用 `cmd /c "... > LOG 2>&1"`。
- **下一步（接力即做）**：
  - 啟動 **M1（Baselines）**：`M1-01`（Bilinear LUT，READY）、`M1-02`（Ridge-log，READY）、`M1-03`（LightGBM，READY）、`M1-04`（VT Ratio & Size Scaling，READY）；完成 `M1-01` 後解鎖 `M1-05`（Ridge+）。

---

## 歷史接續點：Plan v4 M0 桌機流水線 S1 首次中斷（2026-12-04 22:42）

- **Git 分支 / Commit**：`plan-v4` @ `9712393`（已 pull 至 `6f6f897` 並 push `FAILED_S1.md`）
- **執行手冊**：[PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md](docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md)（S0–S11，做完 S11 停止、不進入 M1）
- **Python 環境**：`F:\ana\envs\nldm-v4\python.exe`（conda `nldm-v4`，GTX 1070 8GB）
- **已完成**：
  - 12/03 遺留的 20 個 untracked log／暫存資料夾已備份移至 repo 外的 `C:\Users\User\claude_project\untracked_backup_20261204`。
  - **S0 PASS**：`git status` 乾淨，`pytest tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py` **40 passed in 9.26s**。
- **中斷原因（S1 首次失敗）**：
  - 執行 `scripts/plan_v4_w2.py` 於 `src/plan_v4_data.py:135` 發生 `pyarrow.lib.ArrowMemoryError: malloc of size 982806400 failed`（當時系統可用虛擬記憶體僅 8.37 GB）。
  - 已依規則 5 寫入 [FAILED_S1.md](experiments/plan_v4/m0/FAILED_S1.md) 並連同 [S1_plan_v4_w2.log](experiments/plan_v4/m0/logs/S1_plan_v4_w2.log) commit & push（`9712393`），未修改任何程式碼。
  - 後續量測主機記憶體已釋放至 **14.32 GB 可用實體 RAM / 19.09 GB 可用虛擬記憶體（Commit）**。
- **下一步（接力即做）**：
  1. 若本 `HANDOFF.md` 尚未 commit，先 commit 或保留乾淨工作目錄（注意 S0/S2 對 `git status` 的要求）。
  2. 從 **S1** 重跑 `scripts/plan_v4_w2.py`，通過後依序完成 **S2 → S11**（S1–S5 M0-01/M0-02 → S6 `src/plan_v4_metrics.py` → S7 文件修正 → S8 `src/plan_v4_train.py` + M0-04 tiny overfit → S9–S10 M0-03 15 runs target transform pilot → S11 停止並回報）。
  3. 嚴守手冊規則 0：不可修改 6 個凍結檔、不可 commit parquet/`data/cache/`/`.pt`/`metadata.json`、M0 不算 test 指標、log 用 `cmd /c "... > LOG 2>&1"`。

---

## 歷史接續點：特徵快取加速實測（72–85.6×）與 Seed 23 診斷完成（2026-12-04）

- **詳細接力與實驗總結**：見 [SESSION_HANDOFF_2026-12-03.md](docs/SESSION_HANDOFF_2026-12-03.md)、[快取加速獨立審查報告](docs/CACHE_SPEEDUP_BENCHMARK_REPORT_2026-12-03.md)、[BUF 外推失敗模式](docs/BUF_EXTRAPOLATION_FAILURE_MODE_2026-12-03.md) 與 [Seed 23 變體對照表](experiments/seed23_diag_20261203/final_summary.md)。
- **原 `model.pt` 驗證（VERIFIED）**：在 GTX 1070 主機以 `src/evaluate_global.py` 直接重評原 `unseen_cell_seed23_modelseed23/model.pt`，以及原程式重訓 `v0_repro_defaults`，皆與原儲存 `metrics.json` **逐位元一致（abs_diff = 0.0）**。
- **瓶頸實測與快取加速（Teamwork Gate 1 PASS / Gate 2 PASS_WITH_NOTES）**：
  - 實測確認原單 epoch 239.5 s 中 **99.71%（238.80 s）耗在 CPU 資料管線**（`build_feature_frame` 佔 161.42 s，其中 regex 解析 `logic_function` 佔 91.4%）；純 GTX 1070 計算僅 2.53 s/epoch。
  - 新增 `src/feature_cache.py`、`src/train_global_cached.py`、`src/benchmark_pipeline.py`、`tests/test_cached_pipeline.py`（`pytest` CPU 14/14、CUDA 5/5 通過；六個凍結來源檔與 `experiments/asap7_generalization_v1/` 未改動）。
  - GTX 1070 8GB 實測：`mmap` **10.36 s/epoch（23.1×）**、`cpu_pinned` **4.07 s/epoch（58.9×）**、`gpu_resident + chunked` **3.33 s/epoch（72.0×，VRAM 1.73 GiB，評估與 `evaluate_global.py` 差 0.0）**、`gpu_resident + global` **2.80 s/epoch（85.6×，VRAM 2.15 GiB）**。結論：**本機 GTX 1070 + 快取已足夠，不值得搬至 Colab T4/L4**。
- **Seed 23 歸因與 BUF 外推確認**：
  - 原版 seed 23 誤差高（33.25 ps）主因是 250k chunk 局部洗牌震盪 + `patience=8` 在 epoch 4 早停。調高 patience=20 降至 **16.43–17.15 ps**；改用全資料集 `global` shuffle 降至 **13.41 ps**（Macro $R^2$ 升至 **0.9409**，單 run 僅 ~2.5–3 分鐘）。
  - `BUFx24_ASAP7_75t`（最大 drive 外推）在所有收斂變體下仍是全體最差 cell（95–140 ps），確認屬 drive 軸結構性外推限制。
- **下一步**：回到 [EXPERIMENT_PLAN.md](docs/experiment-plan/EXPERIMENT_PLAN.md) 推進 Plan v4（補 `|y_true| >= 1 ps` 底線規則 → M0 衝突歸零與防洩漏 → M1 強基準 → M2–M3 套用 `gpu_resident + global` 快取加速）。

---

## 歷史接續點：Global ANN / Ridge 精度比較（2026-11-11）

- 使用者已確認研究問題：**在相同輸入資訊與測試資料下，global ANN 相較 global Ridge，是否降低預測誤差，以及改善幅度多少？**
- 本輪以精度為主；硬體不同的執行時間僅記錄，不作模型加速比較。
- 完整計畫：[PLAN_GLOBAL_ANN_RIDGE_COMPARISON.md](docs/PLAN_GLOBAL_ANN_RIDGE_COMPARISON.md)。可機讀規格：[global_ann_ridge_v1.json](experiments/configs/global_ann_ridge_v1.json)。
- 第一階段：`random_point`、`unseen_cell` × seeds `11,23,37,53,71`，新增 **10 個 Ridge runs**，逐一對照既有 ANN 結果。
- 固定原 42 維特徵、200 個 cell_base 的來源範圍、delay + transition、原 manifest / validation 規則；不在此輪改 L1、v4 arc 特徵或 delay-only。
- **目前狀態：Ridge 正式訓練與評估 10/10 完成；2026-11-11 接回提交 `17a3bdc` 的 ANN metadata 並重新 aggregate，十組來源資格全部 matched。** 本次沒有重訓或重跑 ANN 推論。實作版本 `af9e137`，原有 46 項相關測試通過。詳細結果見 [中文結果報告](docs/RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md) 與 [metadata 核對報告](docs/ANN_METADATA_VALIDATION_20261111.md)。
- 主要結果（五 seeds 的 per-cell macro MAE 均值）保持不變：random-point ANN 13.06 / Ridge 67.82 ps，逐 seed 平均改善 80.75%；unseen-cell ANN 22.33 / Ridge 77.12 ps，改善 71.33%。十組主要差值均支持 ANN 誤差較低。預定雙尾配對 t／Holm 已輸出，校正 p 分別為 5.1574e-9、1.0563e-5；n=5 且切分重疊，推論仍受獨立性與分布假設限制。
- 入口：`src/run_ridge_comparison.py`；[執行指南](docs/GLOBAL_ANN_RIDGE_RUNBOOK.md) 保留聚合命令。已完成來源核對，不需重訓；再次聚合必須提供 `--ann-metadata-dir experiments/global_ann_ridge_metadata`，以免退回 pending。
- **ANN 主機交接已完成：**十份 metadata、十份 history 與十份 per-cell CSV 均已帶回。原 [匯出交接](docs/ANN_METADATA_EXPORT_HANDOFF.md) 保留為操作紀錄；原訓練 commit 為 `0032cdf`（random_point seed 11）與 `b13d5e8`（其餘九組，未改動核心來源），六份核心 source hashes 與既定來源相符。
- 實作包含 float64 串流統計、fit-only 正規化、validation 選 lambda、精確 percentile、逐 cell 指標、配對 CI / Holm、進度與產物 checksum；原 ANN 六個凍結來源檔未修改。
- 執行主機選目前 Ryzen 7 PRO 8840U 筆電（8C/16T、系統可用總 RAM 約 14.7 GiB）；使用 CPU 串流處理，不一次載入全矩陣。
- 十組訓練加評估合計 1,873.73 秒（31.23 分鐘），單組 124.69–248.50 秒，程序峰值記憶體 1.13 GiB；不含開發、等待核准與報告整理。所有 test n、groups、negative targets 均與對應 ANN 吻合。
- ANN 40 份 `metrics.json` 與彙總先前已核對一致；本次十組配對的 history／per-cell 檔也與 metadata／既有指標一致。逐 cell MAE：random-point 1,000/1,000、unseen-cell 197/200 個 cell/run 觀測為 ANN 較低；三個例外均在 unseen-cell seed 23。該 run 最佳 epoch=4、完成 epoch=12，符合 patience=8，誤差原因尚未確定。其餘 30 組不在本次 metadata 核對範圍。
- ANN 權重未帶回，checkpoint hash 只保留原主機記錄，沒有在本機重算；Git blob 也不能證明原訓練沒有未提交修改。不得把 metadata matched 說成完整重現 ANN。
- 原 40-run 實驗是每 run 一個 global model，**沒有按 type 做 L1，也沒有挑少量 cells 縮減來源資料**。以下歷史紀錄的 MAE/R2 混合 delay 與 transition，並非 v4 delay-only 主實驗。

接續方向：本輪 metadata 交接、來源核對與配對彙整已完成，可使用新補充資料分析 seed 23／尾端誤差，再與老師確認後續研究範圍；尚未啟動 L1 或減少資料的新實驗。config 保留執行前鎖定內容；最新比較資格請讀 `aggregate/comparison_status.json` 與 `aggregate/ann_metadata_audit.json`，原 training metadata/status 與 preflight audit 保留各階段的 pending 紀錄，不覆寫為訓練當時已 matched。模型與資料仍留本機，Git 保存小型結果。不要直接呼叫舊 ANN orchestrator，避免在沒有本機 checkpoint 時意外重訓 ANN。

---

## 歷史紀錄：2026-10-29 GPU 主機 ANN 基準

> **更新時間**：2026-10-29 19:20  
> **專案位置**：`C:\Users\User\claude_project\nldm-ann`  
> **Git 分支**：`plan-v4`  
> **Python 環境**：`F:\ana\envs\nldm-v4\python.exe` (`conda activate nldm-v4`)  
> **硬體環境**：本機 GTX 1070 8GB (CUDA 12.6, PyTorch cu126)  
> **訓練狀態**：🎉 **全量 40 Runs 泛化基準訓練已 100% 完成！**

---

## 🎯 任務目標與完成狀態
ASAP7 標準元件庫之神經網路非線性延遲模型 (NLDM-ANN) 的**全量泛化基準訓練 (40 Runs)** 已全數執行完畢，並成功產出最終評估報表。

* **總進度**：**40 / 40 Runs 完工 (100%)**
  * `random_point`：5 / 5 完成 ✅
  * `unseen_cell`：5 / 5 完成 ✅
  * `joint_unseen`：15 / 15 完成 ✅
  * `unseen_corner`：15 / 15 完成 ✅ (FF, SS, TT 各 5 seeds)

---

## 📊 最終泛化成果總覽 (Final Benchmark Results)

詳細報表位於：[`experiments/asap7_generalization_v1/runs/aggregate/`](file:///C:/Users/User/claude_project/nldm-ann/experiments/asap7_generalization_v1/runs/aggregate/)

| 泛化維度 (Mode) | Runs | Micro $R^2$ | Micro MAE (ps) | Micro RMSE (ps) | Macro $R^2$ | Macro MAE (ps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Point** | 5 | **0.9797** | **9.99** | **19.12** | **0.9595** | **13.06** |
| **Unseen Cell** | 5 | **0.9378** | **14.48** | **31.56** | **0.8755** | **22.33** |
| **Unseen Corner** | 15 | **0.8966** | **20.94** | **39.82** | **0.8265** | **25.63** |
| **Joint Unseen** | 15 | **0.8469** | **24.66** | **45.42** | **0.6399** | **35.42** |

---

## 📁 核心產出檔案清單
1. **各 Run 模型與個別評估**：
   * `experiments/asap7_generalization_v1/runs/<run_name>/model.pt` (共 40 份權重)
   * `experiments/asap7_generalization_v1/runs/<run_name>/evaluation/metrics.json`
2. **全域匯總報表**：
   * [`summary_by_mode.csv`](file:///C:/Users/User/claude_project/nldm-ann/experiments/asap7_generalization_v1/runs/aggregate/summary_by_mode.csv)：各模式統計（均值、標準差、95% 信賴區間）
   * [`summary_by_mode_corner.csv`](file:///C:/Users/User/claude_project/nldm-ann/experiments/asap7_generalization_v1/runs/aggregate/summary_by_mode_corner.csv)：細分 PVT Corner 的表現
   * [`run_metrics.csv`](file:///C:/Users/User/claude_project/nldm-ann/experiments/asap7_generalization_v1/runs/aggregate/run_metrics.csv)：全量 40 個 Runs 的單項明細表

---

## 🔍 新 Session 快速檢查指令
```powershell
# 確認 40 個 Runs 模型齊全
(Get-ChildItem C:\Users\User\claude_project\nldm-ann\experiments\asap7_generalization_v1\runs\*\model.pt).Count

# 查看匯總結果
Get-Content C:\Users\User\claude_project\nldm-ann\experiments\asap7_generalization_v1\runs\aggregate\summary_by_mode.csv
```
