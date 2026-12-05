# PLAN v4 M1 桌機執行手冊（2026-12-05）

> **狀態：可執行（2026-12-05）。** agy 與 Claude subagent 兩份審查的必改項已修正（`docs/review/M1_REVIEW_FIXES_2026-12-05.md`）；E3 Size Ratio 已鎖定為格點序號對應。

給 GTX 1070 桌機（`DESKTOP-0P2BF8K`）上的執行者（人或 AI agent）閱讀。**由上往下照順序做，一次只做一個步驟。**
每個步驟都有「通過條件」；沒通過就照「失敗時」處理並**停下來回報**，不要跳到下一步。

- 分支：`plan-v4`；Python：conda 環境 `nldm-v4`（`F:\ana\envs\nldm-v4\python.exe`）。以下的 `python` 都是指這個環境。
- 指令以 PowerShell 撰寫，在 repo 根目錄執行。
- 程式：`src/plan_v4_baselines.py`（方法本體）、`scripts/plan_v4_m1.py`（執行與彙整）、`tests/test_plan_v4_m1.py`。
- 本手冊範圍：M1-01 LUT、M1-02 Ridge-log、M1-03 LightGBM、M1-04 Ratio Scaling。
  **M1-05 Ridge+ 不在本手冊**：定義（LIBMixer 的 reference residual 或 v4 的加特徵版）待指導教授確認後另寫。

## 0. 執行規則

沿用 `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` 第 0 節的 6 條規則，另外：

1. log 存到 `experiments/plan_v4/m1/logs/`，一律用 `cmd /c "python ... > LOG 2>&1"`。
2. M1 只讀特徵快取（`data/cache/plan_v4/features_79ae211cec38_cd58daca32de*`），**不讀 parquet**。最大的 type（AO333/OA333 約 74 萬列）在 Ridge quad 的 E2 refit 可能需要 7–9 GB，M1-S1 會實測峰值（log 的 `[done]` 行有 `peak_rss`）。
3. 每個指令都可以中斷後重跑同一行：已完成的 run 會自動略過。每個 run 先以原子寫入存預測與 per-cell 表，最後才在 `.jsonl` 寫一行（這一行才代表完成）；中斷造成的不完整最後一行會被自動截掉並印出 `[warn]`。
   **不要**手動刪改 `experiments/plan_v4/m1/` 下的結果檔；若要整個重來，先回報。
4. M1 會計算 test 指標，這是 M1 的本體。但所有方法的設定（alpha、LightGBM 組態、迭代數）都只由 validation 決定，程式內已寫死，**不可看 test 結果後改設定重跑**。

## 1. 鎖定規格（在任何 M1 結果產生前寫定，2026-12-05）

以下是 `EXPERIMENT_PLAN.md` 沒寫到、由本次實作補上的決定。結果出來後不得更改；若審查認為要改，必須在跑之前改。

| 項目 | 鎖定內容 | 理由 |
|---|---|---|
| 範圍 | E1 只跑 holdout 0.5（5 份 manifest）；E3 只跑 ≥ 3 sizes 的 17 個 types（76 folds）；E2 4 folds | 計畫刪減清單 |
| 評分口徑 | 主指標 per-cell macro MAE；另報 micro MAE、P90/P99RE（\|y\| ≥ 1 ps）、R²、分 family | 計畫共用規範 |
| E1 評分範圍 | `all`（全部 test 點）與 `l0_tables`（344 張 L0 表的 test 點） | Block 1 要求 L0 交集口徑 |
| E2 評分範圍 | `primary` = 163 cells（排除 4 顆主校準 cell）× reference 有對應的列；`all` = 167 cells × 全部列（只有無 reference 方法有）；`common_ratio_sensitivity` = 排除所有候選校準 cell（12 顆）× 有對應的列，供校準敏感度比較 | Block 2 鎖定規則 |
| E3 評分範圍 | `all` 與 `size_matched`（Size Scaling 有預測的列；所有方法同一組列） | 與 E2 相同原則：主比較只用所有方法都有預測的列 |
| **M1-01 LUT** | E1 每張表只留約一半的點，完整格點的 bilinear 無法定義，因此改用**已知點的 Delaunay 分段線性內插**，表外點用最近已知點（至少 4 點且不共線）擬合平面做線性外插。已知點 = 該表所有非 test 點（train 與 validation 都算，LUT 不需要調參）。主規格用原始 slew/load 軸（與 STA 工具同為線性內插）；`lut_linear_logaxes`（log 軸）只附報。 | 實作上必要的定義 |
| 模型粒度（Ridge、LightGBM） | **每個 topology type 一個模型**（與 L1 同粒度），E3 只訓練 held-out cell 所屬的 type | 讓 L1 MLP 與基準只差在模型類別；E3 與 L1 的 E3 訓練資料相同 |
| 特徵（Ridge、LightGBM） | 與 ANN 完全相同：`plan_v4_train.select_columns`（E2 用 reference VT pin cap） | 資訊對等 |
| Validation | 與 ANN 相同的 `resolve_split`；E1/E3 套用「小 type validation 保底」（`apply_type_validation_floor`）；E2 不需要（每個 type 都有 validation VT） | 共用規範 |
| **M1-02 Ridge-log** | target `signed_log`；欄位以訓練列標準化，變異為 0 的欄位捨去。主規格 `ridge_log_quad`：選定欄位 + `log_slew²`、`log_load²`、`log_slew·log_load` + 其他每個欄位與這 5 個 log 項的乘積（每種 arc/VT/corner 條件各自一個二次曲面）；`ridge_log_linear`（只有選定欄位）附報。alpha 從 1e-8…1e1（10 個，乘在 X'X/n 上）中以 validation per-cell macro MAE（ps）逐 type 選定。求解用分塊 QR 後對 R 做 SVD（不平方條件數），奇異值 ≤ 1e-10 × 最大值的方向視為零空間、權重為 0（例如 `is_rise` 與 `table_cell_rise/fall` 必然共線）；零空間維度記入 `null_dims` | 純線性 log 模型無法表達 slew×load 交互作用，容易被質疑是刻意削弱的對手（Anti-claim A1） |
| **M1-03 LightGBM** | 組態 4 選 1：target ∈ {raw ps, signed_log} × num_leaves ∈ {63, 255}；learning rate 0.05、min_data_in_leaf 20、不抽樣（deterministic；`bin_construct_sample_cnt` = 2,000,000，讓大 type 的直方圖也用全部列，不依 seed 抽樣）、最多 5000 輪、validation 100 輪無進步即停。逐 type 以 validation per-cell macro MAE 選組態 | 小網格、只看 validation |
| E2 refit | Ridge：用選定 alpha 在 train + validation（3 個 VT）重新標準化並重解；LightGBM：用選定組態與 `best_iteration` 在 3 個 VT 上重訓 | 計畫 E2 refit 規則 |
| E2 的 seeds | E2 的 split 只透過 validation VT 依賴 seed（seeds 11/37/71 一組、23/53 一組）；Ridge 與 LightGBM 都是確定性的，相同 split 只算一次，5 個 seed 都寫入結果並標記 `reused_from_seed` | 省一半以上時間；結果與重算相同。**論文須揭露**：E2 每個 fold 只有 2 個不同結果；ANN 對基準的 E2 推論以 fold／cell 為配對單位，不以 seed 為單位 |
| **M1-04 VT Ratio** | 照 `E2_calibration_cells.json`；校準 cell 對應率必須 = 100%、組數必須 24（single_inv 為 6），否則中止。3 組敏感度只在 `common_ratio_sensitivity` 評分 | Block 2 |
| **M1-04 Size Ratio** | 每個**格點位置**（VT、corner、arc 相同，slew 第 i 格、load 第 j 格）在同 type 的訓練 sizes 上以最小平方擬合 delay = a + b/size，代入 held-out size；該位置只有 1 個訓練 size 時不預測（列入 `size_matched` 以外） | 2026-12-05 使用者鎖定。ASAP7 的 load 軸隨 drive 等比例放大（INVx1 0.72–46 fF、INVx13 11.5–737 fF），以數值對應時端點 fold 只有 71–86% 的點對得上；同一格代表相同的相對負載（load / drive），不需外插 load。計畫 Block 2 原文「同一 (slew, load) 格點」在 ASAP7 不成立，已同步修訂 |
| 預測值上限 | `signed_log` 反轉前把 \|u\| 截在 log1p(1e5)（100 ns），截斷數記入結果 | 避免 inf 讓指標失效；截斷數 > 0 要在回報中列出 |

## 2. 步驟

### M1-S0. 同步、安裝 LightGBM、測試

```powershell
git status --short                 # 必須乾淨
git pull origin plan-v4
conda activate nldm-v4
python -m pip install lightgbm==4.6.0 psutil
python -c "import lightgbm; print(lightgbm.__version__)"
python -m pytest tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py tests/test_plan_v4_metrics.py tests/test_plan_v4_m1.py -q
New-Item -ItemType Directory -Force experiments/plan_v4/m1/logs | Out-Null
```

- **通過條件**：印出 `4.6.0`；pytest 全部通過。
- **失敗時**：依規則 5 寫 `experiments/plan_v4/m1/FAILED_M1-S0.md`。

### M1-S1. 小規模試跑與計時（結果不 commit）

```powershell
cmd /c "python scripts/plan_v4_m1.py ridge --types INV NAND2 AOI22 AO333 --seeds 11 --out-root experiments/plan_v4/m1_smoke > experiments/plan_v4/m1/logs/S1_smoke_ridge.log 2>&1"; "exit=$LASTEXITCODE"
cmd /c "python scripts/plan_v4_m1.py lgbm --types INV NAND2 AOI22 AO333 --seeds 11 --out-root experiments/plan_v4/m1_smoke > experiments/plan_v4/m1/logs/S1_smoke_lgbm.log 2>&1"; "exit=$LASTEXITCODE"
cmd /c "python scripts/plan_v4_m1.py lut --seeds 11 --out-root experiments/plan_v4/m1_smoke > experiments/plan_v4/m1/logs/S1_smoke_lut.log 2>&1"; "exit=$LASTEXITCODE"
Get-Content experiments/plan_v4/m1/logs/S1_smoke_*.log -Tail 6
```

- 三個指令各自要 `exit=0`。lut 這行是完整的 E1 seed 11（全部 122,020 張表，每張 24 個 test 點），用來量真實時間。
- 記下三個 log 最後 `[done] ... Ns peak_rss=...` 的秒數與記憶體峰值，以及桌機總 RAM，寫進回報：
  - LUT 全部 ≈ lut 秒數 × 5。
  - Ridge、LightGBM：smoke 含最大的 type AO333，jsonl 的 `info.per_type.<type>` 沒有逐 type 秒數，請回報每個 run 的總秒數；正式時間依 type 列數比例估算後回報，**不要自行開始 S2 以後的步驟**，等確認時間可接受。
  - `peak_rss` 超過桌機 RAM 的 70% 時停下來回報。
  - 若顯示 `n/a (pip install psutil)`，執行 `python -m pip install psutil` 後重跑 smoke。
- **通過條件**：exit 全為 0；log 中沒有 `Traceback`。
- **失敗時**：依規則 5 回報。`experiments/plan_v4/m1_smoke/` **不要 commit**（結束後可刪除）。

### M1-S2. M1-01 LUT（E1 × 5 seeds）

```powershell
cmd /c "python scripts/plan_v4_m1.py lut > experiments/plan_v4/m1/logs/S2_lut.log 2>&1"; "exit=$LASTEXITCODE"
Get-Content experiments/plan_v4/m1/logs/S2_lut.log -Tail 12
```

- **通過條件**：exit=0；`lut_linear` 與 `lut_linear_logaxes` 各 5 行結果。

### M1-S3. M1-04 Ratio Scaling（E2 VT ratio 4 種校準 × 4 folds；E3 size ratio 76 folds）

```powershell
cmd /c "python scripts/plan_v4_m1.py ratio > experiments/plan_v4/m1/logs/S3_ratio.log 2>&1"; "exit=$LASTEXITCODE"
Get-Content experiments/plan_v4/m1/logs/S3_ratio.log -Tail 12
```

- **通過條件**：exit=0。
- **失敗時**：
  - `calibration match rate` 或 `k_vt groups` 錯誤：校準 cell 的資料與規格不符，不要換 cell，依規則 5 回報。
  - `missing predictions in required scope size_matched`：不應發生，回報。
- 另外檢查（寫進回報，不影響通過）：`experiments/plan_v4/m1/size_ratio/E3.jsonl` 中每個 fold 的 `size_match_rate`。
  正常應全為 1.0（同 type 各 size 的 arc 相同）。若有 fold 低於 0.95，代表某些 size 缺 arc，**停下來回報**，列出該 fold 與缺少的 arc。

### M1-S4. M1-02 Ridge-log（E1、E2、E3）

```powershell
cmd /c "python scripts/plan_v4_m1.py ridge > experiments/plan_v4/m1/logs/S4_ridge.log 2>&1"; "exit=$LASTEXITCODE"
Get-Content experiments/plan_v4/m1/logs/S4_ridge.log -Tail 12
```

- **通過條件**：exit=0。中斷就重跑同一行。

### M1-S5. M1-03 LightGBM（E1、E2、E3）

```powershell
cmd /c "python scripts/plan_v4_m1.py lgbm > experiments/plan_v4/m1/logs/S5_lgbm.log 2>&1"; "exit=$LASTEXITCODE"
Get-Content experiments/plan_v4/m1/logs/S5_lgbm.log -Tail 12
```

- 最耗時的一步。可以分段：`--exp E3`、`--exp E1`、`--exp E2` 分三次跑，log 檔名分別加上 `_E1` 等。
- **通過條件**：exit=0。

### M1-S6. 彙整與 GO 檢查

```powershell
cmd /c "python scripts/plan_v4_m1.py summary > experiments/plan_v4/m1/logs/S6_summary.log 2>&1"; "exit=$LASTEXITCODE"
Get-Content experiments/plan_v4/m1/logs/S6_summary.log -Tail 8
git status --short
```

- summary 會：檢查每個方法的 run 數是否齊全；檢查沒有非有限值；從存下的預測重新計算每個 run 的 MAE 並與記錄比對。
- **通過條件**：最後一行 `M1 SUMMARY PASS`。
- **失敗時**：把 `summary.json` 的 `problems` 寫進 `FAILED_M1-S6.md`，依規則 5 回報。
- 通過後檢查結果檔大小：`Get-ChildItem experiments/plan_v4/m1 -Recurse -File | Sort-Object Length -Descending | Select-Object -First 5 FullName, Length`。
  單檔超過 5 MB 時先回報，不要 commit。
- commit（只加這個資料夾）：

```powershell
git add experiments/plan_v4/m1
git commit -m "exp(plan-v4): M1 baselines (LUT, Ridge-log, LightGBM, ratio scaling)"
git pull --rebase origin plan-v4
git push origin plan-v4
```

### M1-S7. 停止並回報

**不要開始 M2，也不要動 tracker 以外的計畫文件。** 回報：

1. `experiments/plan_v4/m1/summary.md` 的主表（E1 `all`、E2 `primary` 分內插／外插、E3 `size_matched` 分內插／外插）。
2. 各步驟實際耗時。
3. 任何 `clipped` > 0 的 run（在 jsonl 的 `info.per_type.*.clipped`）。
4. M1-S3 的 `size_match_rate` 最小值，與 VT ratio 的 24 組 `k_vt`（在 `vt_ratio/E2.jsonl` 的 `info.k_vt`）。
