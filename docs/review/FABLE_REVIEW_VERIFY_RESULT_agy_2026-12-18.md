# NLDM-ANN Plan v4 併行實驗與桌機驗證完整總報告（2026-12-18 100% 完工版）

- **分支 / Commit**：`plan-v4` @ `d3cf633`（由 `2a356f3` Fast-forward 拉取，受審基準含 `bf8247b` / `44a0dd5`）
- **Repo 唯讀檢查**：`C:\Users\User\claude_project\nldm-ann` 程式碼、manifests 與既有實驗結果全程零修改（僅更新 `HANDOFF.md` 接力紀錄，未 commit／push）
- **執行狀態**：**100% 完成**（`pytest` 101+5 passed、`M1-06 refcopy` 4/4 折 + 1,321 runs GO summary PASS、`M1-05 ridgeplus --val-only` `INV` smoke + 全量 4 折 A/B/C 驗證比較未開 test、`AGY_VERIFY_FABLE_REVIEW_2026-12-17.md` 全 46 條獨立項核對完畢）。

---

## Part 1：Track 1 新基準實驗與桌機測試完整成果

### 1.1 桌機 `pytest` 全套驗證（PASS）
- `plan_v4` 5 個測試檔（`test_plan_v4_{m1,metrics,train,w1,w2}.py`）：**`101 passed in 533.00s`**（`bf8247b` 88 ＋ `8912150` refcopy 2 ＋ `d3cf633` ridgeplus 11 = 101）。
- 6 個凍結檔與快取管線測試（`test_cached_pipeline.py`）：**`5 passed in 57.66s`**（含 `test_frozen_sources_and_baseline_untouched` `1 passed`）。

### 1.2 M1-06 `refcopy`（Tier 2 下限 `k=1` 照抄 reference VT，100% 完成並通過 GO Summary）
- 耗時：`118s`，`peak_rss=3.89GB`，無 `all` scope。
- 結果存於 `F:\nldm-ann-work\m1_tier2\ref_copy\E2.jsonl`；測試預測與逐 cell 表存於 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\ref_copy\`。
- 納入原 10 個 M1 方法後於 `F:\nldm-ann-work\m1_with_refcopy\` 執行 `plan_v4_m1.py summary`：**`M1 SUMMARY PASS`**（`Runs rechecked from saved predictions: 1321`、`clipped_predictions: 0`）。

| Scope | Regime | Macro MAE (ps) | Micro MAE (ps) | Macro P90RE (%) | Macro P99RE (%) | Macro R2 |
|---|---|---:|---:|---:|---:|---:|
| `primary` | interpolation | **19.2336** | 20.9062 | 35.5804 | 77.5742 | 0.8622 |
| `primary` | extrapolation | **29.2138** | 31.4965 | 59.5544 | 203.1823 | 0.6403 |
| `common_ratio_sensitivity` | interpolation | **19.4048** | 20.9408 | 35.4901 | 76.8542 | 0.8616 |
| `common_ratio_sensitivity` | extrapolation | **29.4664** | 31.5463 | 59.3489 | 201.9573 | 0.6389 |

### 1.3 M1-05 `ridgeplus --val-only`（全量 4 折 A / B / C 驗證 VT 比較，**嚴守未開 `--open-test`**）
- **Smoke (`--types INV`)**：`133s`, `peak_rss=4.68GB`，存於 `F:\nldm-ann-work\m1_tier2\ridge_plus_val_only_smoke_INV.json`。
- **全量 E2（86 types × 4 折 × 2 驗證 VT = 688 組）**：`2768s`（與 `V-X7` 併行），`peak_rss=8.49GB`，存於 `F:\nldm-ann-work\m1_tier2\ridge_plus_val_only_ABC.json`。
- **完整性與防洩漏核對**：JSON 內含 `'test'` 的鍵為 `[]`（0 筆）、`n_dropped_unmatched` 全 688 組皆為 `0`、合理性檢核（`val_macro_MAE > ref_copy_k1`）`0` 違例。
- **全量 E2 8 組驗證設定 Pooled `val_macro_MAE`（ps）**：

| Fold | Regime | Ref VT | Val VT | Seeds | `ref_copy_k1` | `ridge_plus_A` (純殘差) | `ridge_plus_B` (純輸入) | `ridge_plus_C` (殘差+輸入) |
|---|---|---|---|---|---:|---:|---:|---:|
| `E2_SLVT` | extrapolation | RVT | LVT | [11,37,71] | 19.2346 | 5.1977 | **5.1915** | 5.2018 |
| `E2_SLVT` | extrapolation | RVT | SRAM | [23,53] | 28.1172 | 10.8746 | 11.3453 | **10.8672** |
| `E2_LVT` | interpolation | RVT | SLVT | [11,37,71] | 30.3188 | **8.0619** | 8.3971 | 8.0777 |
| `E2_LVT` | interpolation | RVT | SRAM | [23,53] | 28.1172 | **14.7395** | 15.8889 | 14.7620 |
| `E2_RVT` | interpolation | LVT | SLVT | [11,37,71] | 11.1142 | **6.0426** | 6.3181 | 6.0876 |
| `E2_RVT` | interpolation | LVT | SRAM | [23,53] | 47.3506 | **21.9568** | 23.4474 | 21.9835 |
| `E2_SRAM` | extrapolation | RVT | LVT | [23,53] | 19.2346 | **3.2745** | 3.4485 | 3.2815 |
| `E2_SRAM` | extrapolation | RVT | SLVT | [11,37,71] | 30.3188 | 4.9815 | 5.0881 | **4.9450** |
| **AVG Interp** | interpolation | — | 等權 | — | 29.2252 | **12.7002** | 13.5129 | 12.7277 |
| **AVG Extrap** | extrapolation | — | 等權 | — | 24.2263 | 6.0821 | 6.2684 | **6.0739** |
| **AVG All 4 Folds** | all | — | 等權 | — | 26.7258 | **9.3911** | 9.8906 | 9.4008 |

- **關鍵實證發現（回應 `RIDGEPLUS_SPEC.md` §3.2 與 §6.1-2）**：
  1. 在 `alpha=1e-8` 下，688 組實測 `median |B - C| = 8.791e-7 ps`、`max |B - C| = 1.149e-5 ps`（`max rel = 1.096e-6`），完全驗證 §3.2 的極限代數等價性。
  2. 但在驗證 VT 選出的最佳正則化 `alpha` 下（`A/C` 中位 `alpha=0.01`，`C` 眾數 `alpha=1`；`B` 中位與眾數皆 `0.001`），**殘差連接（往 `1×slog_ref` 收縮的 A 與 C）明顯優於純輸入（往 0 收縮的 B）約 `0.49–0.50 ps`**（8 組中 C 贏 B 達 7 組，幅度 `+2.89%`～`+7.63%`）。這直接推翻了事前「效果幾乎全來自未記載的 `slog_ref` 輸入」之擔憂。
  3. **變體 A（純殘差、不加 `slog_ref` 輸入）與變體 C（兩者皆有）在全量 4 折幾乎完全持平（`9.3911` vs `9.4008 ps`，差 `0.0097 ps`），且 A 在 8 組中有 5 組略勝 C（含全部 4 個內插驗證設定）**；變體 A 更完全貼合 LIBMixer §4.1.3 原文文字定義。使用者於審閱本 `--val-only` 結果後正式鎖定 **變體 A** 為主版本並授權開啟 `--open-test`。

### 1.4 M1-05 `ridge_plus_A` 鎖定主版本測試集（`--open-test --variant A`）正式結果與 1,341 Runs GO 驗證
- **執行規格**：鎖定單一變體 `A`（未開啟 B/C 測試集）；四折 × 五 seeds 共 20 runs（每折 2 個相異驗證 VT 結果），耗時 `1754s`（4 執行緒續跑段，含 `E2_LVT_s11` 原先段），`peak_rss=9.34GB`。
- **GO 檢查（含 M1-01..M1-06 全量 12 方法）**：`M1 SUMMARY PASS`，`runs_rechecked = 1341`（1,317 + 4 `ref_copy` + 20 `ridge_plus_A`），`problems = []`，`clipped_predictions = 0`，`n_dropped_unmatched = 0`，`reference_match_rate` 為 `SLVT/LVT/SRAM = 1.0`、`RVT = 0.999083`。

| Scope | Regime | Macro MAE (3:2, ps) | Macro MAE (等權, ps) | Micro MAE (ps) | Macro P90RE (%) | Macro P99RE (%) | Macro R2 |
|---|---|---:|---:|---:|---:|---:|---:|
| `primary` | interpolation | **4.1834** | **4.1826** | 4.1065 | 11.9833 | **34.7385** | **0.9906** |
| `primary` | extrapolation | **11.2816** | **11.3240** | 11.3001 | 27.4291 | **87.3070** | **0.9503** |
| `common_ratio_sensitivity` | interpolation | 4.2156 | 4.2155 | 4.1107 | 11.9572 | 34.3393 | 0.9905 |
| `common_ratio_sensitivity` | extrapolation | 11.3623 | 11.4037 | 11.3138 | 27.3570 | 86.9097 | 0.9504 |
| `matched_all` | interpolation | 4.1958 | 4.1952 | 4.1069 | 12.0126 | 34.9467 | 0.9906 |
| `matched_all` | extrapolation | 11.3704 | 11.4147 | 11.3048 | 27.6361 | 88.6112 | 0.9501 |

**`ridge_plus_A` E2 逐折 `primary` 等權 Macro MAE（ps）**：`SLVT` **`6.5272`**｜`LVT` **`4.3765`**｜`RVT` **`3.9887`**｜`SRAM` **`16.1209`**。

**E2 主表（`primary` scope）完整基準總覽**：

| Tier | Method | Interp Macro MAE (3:2 / 等權, ps) | Extrap Macro MAE (3:2 / 等權, ps) | Interp P99RE (%) | Extrap P99RE (%) | Interp R2 | Extrap R2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Tier 1 (無 ref) | `ridge_log_quad` | 8.4929 / 8.5193 | 13.6442 / 13.6431 | 45.26 | 108.01 | 0.9553 | 0.9134 |
| Tier 1 (無 ref) | `ridge_log_linear` | 15.2139 / 15.2157 | 19.3107 / 19.3154 | 63.08 | 118.25 | 0.8786 | 0.8291 |
| Tier 1 (無 ref) | `lgbm` | 19.2347 / 19.2349 | 21.0183 / 21.3686 | 76.90 | 98.06 | 0.8621 | 0.8674 |
| Tier 2 (有 ref, 零校準) | `ref_copy` (`k=1`) | 19.2336 | 29.2138 | 77.57 | 203.18 | 0.8622 | 0.6403 |
| Tier 2 (有 ref, 零校準) | **`ridge_plus_A`** | **4.1834 / 4.1826** | **11.2816 / 11.3240** | **34.74** | **87.31** | **0.9906** | **0.9503** |
| Tier 3 (有 ref + 4 校準) | `vt_ratio` | **3.4725** | **5.8365** | 52.14 | 126.95 | 0.9937 | 0.9823 |

#### 完整 `analyze_m1_tier2.py` 原始輸出
```text
=== M1-06 ref_copy E2.jsonl ===
Total records: 4
Scopes present: ['common_ratio_sensitivity', 'primary'] (has 'all'? False)

--- Scope: primary ---
manifest   regime         ref_vt match_rate  macro_MAE  micro_MAE macro_RMSE micro_RMSE  macro_P90  macro_P99   macro_R2    n_rows n_cells
E2_SLVT    extrapolation  RVT      1.000000    30.3048    32.8458    42.0450    45.1412    87.0071   359.0240     0.4191   1489992     163
E2_LVT     interpolation  RVT      1.000000    19.2336    20.9062    26.6027    28.6296    41.8075   106.5134     0.8308   1489992     163
E2_RVT     interpolation  LVT      0.999083    19.2336    20.9062    26.6027    28.6296    29.3533    48.6349     0.8937   1489992     163
E2_SRAM    extrapolation  RVT      1.000000    28.1228    30.1472    39.9779    42.7126    32.1017    47.3406     0.8615   1489992     163
AVG_interp interpolation  -               -    19.2336    20.9062    26.6027    28.6296    35.5804    77.5742     0.8622   2979984   [163]
AVG_extrap extrapolation  -               -    29.2138    31.4965    41.0115    43.9269    59.5544   203.1823     0.6403   2979984   [163]

--- Scope: common_ratio_sensitivity ---
manifest   regime         ref_vt match_rate  macro_MAE  micro_MAE macro_RMSE micro_RMSE  macro_P90  macro_P99   macro_R2    n_rows n_cells
E2_SLVT    extrapolation  RVT      1.000000    30.5715    32.9000    42.4178    45.2024    86.6597   356.7277     0.4167   1481172     155
E2_LVT     interpolation  RVT      1.000000    19.4048    20.9408    26.8429    28.6686    41.6852   105.1821     0.8300   1481172     155
E2_RVT     interpolation  LVT      0.999083    19.4048    20.9408    26.8429    28.6686    29.2950    48.5263     0.8933   1481172     155
E2_SRAM    extrapolation  RVT      1.000000    28.3613    30.1926    40.3311    42.7674    32.0382    47.1869     0.8611   1481172     155
AVG_interp interpolation  -               -    19.4048    20.9408    26.8429    28.6686    35.4901    76.8542     0.8616   2962344   [155]
AVG_extrap extrapolation  -               -    29.4664    31.5463    41.3744    43.9849    59.3489   201.9573     0.6389   2962344   [155]

=== M1-05 Smoke INV: F:\nldm-ann-work\m1_tier2\ridge_plus_val_only_smoke_INV.json ===
Top-level keys: ['folds', 'main_variant_default', 'purpose', 'seeds', 'types', 'variants']
purpose: M1-05 Ridge+ variant comparison on the validation VT only; no test rows used, no test metric computed
variants: ['A', 'B', 'C'], types: ['INV'], seeds: [11, 23, 37, 53, 71]
Keys containing 'test' (excluding purpose): []

--- Pooled val_macro_MAE (8 fold x valvt settings) ---
fold      regime        ref  valvt seeds          n_rows n_cells   ref_copy_k1  ridge_plus_A  ridge_plus_B  ridge_plus_C
E2_SLVT   extrapolation RVT  LVT   [11, 37, 71]     3234      11       15.1115        5.0247        5.1300        5.1350
E2_SLVT   extrapolation RVT  SRAM  [23, 53]         3234      11       21.7714       10.4024       10.8292       10.4051
E2_LVT    interpolation RVT  SLVT  [11, 37, 71]     3234      11       24.3380        6.8119        7.6317        6.7929
E2_LVT    interpolation RVT  SRAM  [23, 53]         3234      11       21.7714       13.3193       14.8598       13.3082
E2_RVT    interpolation LVT  SLVT  [11, 37, 71]     3234      11        9.2265        5.1441        5.9772        5.1264
E2_RVT    interpolation LVT  SRAM  [23, 53]         3234      11       36.8829       16.6701       18.7922       16.5930
E2_SRAM   extrapolation RVT  LVT   [23, 53]         3234      11       15.1115        2.8525        2.9826        2.9782
E2_SRAM   extrapolation RVT  SLVT  [11, 37, 71]     3234      11       24.3380        3.9605        4.5250        3.9521

--- Per-fold equal-weight average across 2 validation VTs ---
fold           regime           ref_copy_k1  ridge_plus_A  ridge_plus_B  ridge_plus_C
E2_SLVT        extrapolation        18.4415        7.7136        7.9796        7.7700
E2_LVT         interpolation        23.0547       10.0656       11.2457       10.0506
E2_RVT         interpolation        23.0547       10.9071       12.3847       10.8597
E2_SRAM        extrapolation        19.7247        3.4065        3.7538        3.4652
AVG_interpolat interpolation        23.0547       10.4864       11.8152       10.4551
AVG_extrapolat extrapolation        19.0831        5.5600        5.8667        5.6176
AVG_ALL_4FOLD  all                  21.0689        8.0232        8.8410        8.0364

Per-(fold,valvt) type counts: [1] (entries=8)
Sanity check (val_macro_MAE > ref_copy_k1): 0 violations -> []

Non-zero n_dropped_unmatched entries: 0

n_ref_rows_train / n_train across 8 (fold,valvt,type) entries: min=0.500000, median=0.500000, max=0.500000
  Entries where n_ref_rows_train / n_train != 0.5: 0

Alpha distribution per variant (across all fold x valvt x type):
  Variant A (n=8): min=0.0001, median=1, max=1, mode=1 (5/8)
    counts: 0.0001:1, 0.01:1, 0.1:1, 1:5
  Variant B (n=8): min=1e-08, median=0.0001, max=0.01, mode=0.0001 (4/8)
    counts: 1e-08:1, 1e-05:1, 0.0001:4, 0.01:2
  Variant C (n=8): min=0.0001, median=1, max=1, mode=1 (5/8)
    counts: 0.0001:2, 0.1:1, 1:5

Variant B vs C (at each variant's chosen optimal alpha, pooled val_macro_MAE):
  E2_SLVT val=LVT: B=5.1300, C=5.1350, B-C=-0.0050 ps (-0.10%)
  E2_SLVT val=SRAM: B=10.8292, C=10.4051, B-C=+0.4241 ps (+4.08%)
  E2_LVT val=SLVT: B=7.6317, C=6.7929, B-C=+0.8388 ps (+12.35%)
  E2_LVT val=SRAM: B=14.8598, C=13.3082, B-C=+1.5516 ps (+11.66%)
  E2_RVT val=SLVT: B=5.9772, C=5.1264, B-C=+0.8508 ps (+16.60%)
  E2_RVT val=SRAM: B=18.7922, C=16.5930, B-C=+2.1991 ps (+13.25%)
  E2_SRAM val=LVT: B=2.9826, C=2.9782, B-C=+0.0044 ps (+0.15%)
  E2_SRAM val=SLVT: B=4.5250, C=3.9521, B-C=+0.5728 ps (+14.49%)

Variant B vs C at alpha=1e-8 (across 8 fold x valvt x type):
  median |B-C| = 2.341e-07 ps
  max    |B-C| = 1.130e-06 ps at ('E2_RVT', 'SRAM', 'INV')
  max rel|B-C| = 1.054e-07 at ('E2_SLVT', 'LVT', 'INV')

=== M1-05 Full E2 A/B/C: F:\nldm-ann-work\m1_tier2\ridge_plus_val_only_ABC.json ===
Top-level keys: ['folds', 'main_variant_default', 'purpose', 'seeds', 'types', 'variants']
purpose: M1-05 Ridge+ variant comparison on the validation VT only; no test rows used, no test metric computed
variants: ['A', 'B', 'C'], types: None, seeds: [11, 23, 37, 53, 71]
Keys containing 'test' (excluding purpose): []

--- Pooled val_macro_MAE (8 fold x valvt settings) ---
fold      regime        ref  valvt seeds          n_rows n_cells   ref_copy_k1  ridge_plus_A  ridge_plus_B  ridge_plus_C
E2_SLVT   extrapolation RVT  LVT   [11, 37, 71]  1494402     167       19.2346        5.1977        5.1915        5.2018
E2_SLVT   extrapolation RVT  SRAM  [23, 53]      1494402     167       28.1172       10.8746       11.3453       10.8672
E2_LVT    interpolation RVT  SLVT  [11, 37, 71]  1494402     167       30.3188        8.0619        8.3971        8.0777
E2_LVT    interpolation RVT  SRAM  [23, 53]      1494402     167       28.1172       14.7395       15.8889       14.7620
E2_RVT    interpolation LVT  SLVT  [11, 37, 71]  1494402     167       11.1142        6.0426        6.3181        6.0876
E2_RVT    interpolation LVT  SRAM  [23, 53]      1494402     167       47.3506       21.9568       23.4474       21.9835
E2_SRAM   extrapolation RVT  LVT   [23, 53]      1494402     167       19.2346        3.2745        3.4485        3.2815
E2_SRAM   extrapolation RVT  SLVT  [11, 37, 71]  1494402     167       30.3188        4.9815        5.0881        4.9450

--- Per-fold equal-weight average across 2 validation VTs ---
fold           regime           ref_copy_k1  ridge_plus_A  ridge_plus_B  ridge_plus_C
E2_SLVT        extrapolation        23.6759        8.0361        8.2684        8.0345
E2_LVT         interpolation        29.2180       11.4007       12.1430       11.4198
E2_RVT         interpolation        29.2324       13.9997       14.8828       14.0355
E2_SRAM        extrapolation        24.7767        4.1280        4.2683        4.1133
AVG_interpolat interpolation        29.2252       12.7002       13.5129       12.7277
AVG_extrapolat extrapolation        24.2263        6.0821        6.2684        6.0739
AVG_ALL_4FOLD  all                  26.7258        9.3911        9.8906        9.4008

Per-(fold,valvt) type counts: [86] (entries=8)
Sanity check (val_macro_MAE > ref_copy_k1): 0 violations -> []

Non-zero n_dropped_unmatched entries: 0

n_ref_rows_train / n_train across 688 (fold,valvt,type) entries: min=0.500000, median=0.500000, max=0.538462
  Entries where n_ref_rows_train / n_train != 0.5: 18
    ('E2_SLVT', 'LVT', 'HA', 1960, 3724, 0.5263157894736842)
    ('E2_SLVT', 'LVT', 'XNOR2', 4116, 7644, 0.5384615384615384)
    ('E2_SLVT', 'LVT', 'XOR2', 4116, 7644, 0.5384615384615384)
    ('E2_SLVT', 'SRAM', 'HA', 1960, 3724, 0.5263157894736842)
    ('E2_SLVT', 'SRAM', 'XNOR2', 4116, 7644, 0.5384615384615384)
    ('E2_SLVT', 'SRAM', 'XOR2', 4116, 7644, 0.5384615384615384)
    ('E2_LVT', 'SLVT', 'HA', 1960, 3724, 0.5263157894736842)
    ('E2_LVT', 'SLVT', 'XNOR2', 4116, 7644, 0.5384615384615384)
    ('E2_LVT', 'SLVT', 'XOR2', 4116, 7644, 0.5384615384615384)
    ('E2_LVT', 'SRAM', 'HA', 1960, 3724, 0.5263157894736842)

Alpha distribution per variant (across all fold x valvt x type):
  Variant A (n=688): min=1e-08, median=0.01, max=10, mode=0.001 (136/688)
    counts: 1e-08:49, 1e-07:2, 1e-06:16, 1e-05:23, 0.0001:103, 0.001:136, 0.01:90, 0.1:132, 1:132, 10:5
  Variant B (n=688): min=1e-08, median=0.001, max=1, mode=0.001 (196/688)
    counts: 1e-08:73, 1e-07:1, 1e-06:21, 1e-05:40, 0.0001:142, 0.001:196, 0.01:172, 0.1:36, 1:7
  Variant C (n=688): min=1e-08, median=0.01, max=10, mode=1 (138/688)
    counts: 1e-08:66, 1e-06:12, 1e-05:26, 0.0001:97, 0.001:124, 0.01:85, 0.1:136, 1:138, 10:4

Variant B vs C (at each variant's chosen optimal alpha, pooled val_macro_MAE):
  E2_SLVT val=LVT: B=5.1915, C=5.2018, B-C=-0.0104 ps (-0.20%)
  E2_SLVT val=SRAM: B=11.3453, C=10.8672, B-C=+0.4781 ps (+4.40%)
  E2_LVT val=SLVT: B=8.3971, C=8.0777, B-C=+0.3194 ps (+3.95%)
  E2_LVT val=SRAM: B=15.8889, C=14.7620, B-C=+1.1269 ps (+7.63%)
  E2_RVT val=SLVT: B=6.3181, C=6.0876, B-C=+0.2305 ps (+3.79%)
  E2_RVT val=SRAM: B=23.4474, C=21.9835, B-C=+1.4640 ps (+6.66%)
  E2_SRAM val=LVT: B=3.4485, C=3.2815, B-C=+0.1670 ps (+5.09%)
  E2_SRAM val=SLVT: B=5.0881, C=4.9450, B-C=+0.1431 ps (+2.89%)

Variant B vs C at alpha=1e-8 (across 688 fold x valvt x type):
  median |B-C| = 8.791e-07 ps
  max    |B-C| = 1.149e-05 ps at ('E2_LVT', 'SRAM', 'NAND5')
  max rel|B-C| = 1.096e-06 at ('E2_SRAM', 'LVT', 'OAI21')
```

---

## Part 2：`AGY_VERIFY_FABLE_REVIEW_2026-12-17.md` 完整逐條驗證報告（46 / 46 完工）

### 最終總統計（46 條獨立項目，含 `B1..B19` 逐條展開）
- **第一節（程式與測試，`V-X1`–`V-X9`）**：**9 PASS / 0 FAIL / 0 待確認**（全數通過）
- **第二節（桌機資料事實複核，`V-F1`–`V-F7`）**：**6 PASS / 1 FAIL / 0 待確認**（FAIL：`V-F1`）
- **第三節（計畫文件一致性，`V-D1`–`V-D6`）**：**4 PASS / 2 FAIL / 0 待確認**（FAIL：`V-D2`、`V-D6`）
- **第四節（文獻與書目，`V-L1`–`V-L4`、`V-L5/B1..B19`、`V-L6` 共 24 條）**：**8 PASS / 3 FAIL / 13 待確認**（FAIL：`V-L4`、`V-L5/B8`、`V-L5/B9`；13 條待確認為桌機無筆電 `.gitignore` PDF／`reports/`／付費牆全文）
- **總計**：**27 PASS / 6 FAIL / 13 待確認**

### [V-X7] PASS
- **證據**：
  1. 僅複製 repo `experiments/plan_v4/m1/*/E*.jsonl`（原 M1-01..M1-04 之 10 個方法，未覆寫 repo 內 summary）至 `F:\nldm-ann-work\verify_2026-12-17\m1_summary`，執行 `scripts/plan_v4_m1.py summary --cache-dir F:\nldm-ann-work\data\cache\plan_v4 --pred-root F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1 --out-root F:\nldm-ann-work\verify_2026-12-17\m1_summary`（log：`F:\nldm-ann-work\verify_2026-12-17\V_X7_summary.log`）：輸出 `M1 SUMMARY PASS`，`problems=[]`，`runs_rechecked=1317`，`clipped_predictions=[]`。
  2. 以 `F:\nldm-ann-work\verify_2026-12-17\scripts\verify_vx7.py` 逐列比對 `m1_summary/summary.json["table"]` 與 repo 已提交之 `experiments/plan_v4/m1/summary.json["table"]`（各 54 列）：**`0` 筆不一致，`Max absolute diff = 0.000e+00`，`Max relative diff = 0.000e+00`**；新鍵 `table_e2_equal_valvt`（18 列）與 `table_e2_equal_valvt_per_fold`（36 列）皆已產出。
  3. 從原始 `E2.jsonl` 獨立手算 `ridge_log_quad`、`ridge_log_linear`、`lgbm` 三個方法於 `primary` scope 的等權值（各折先同驗證 VT 平均再兩驗證 VT 等權，再同 regime 平均），與 `table_e2_equal_valvt` 與 `table_e2_equal_valvt_per_fold` 最大差值僅 `4.995e-11`（純浮點捨入）：
     - `ridge_log_quad`：interp `8.5193160144` / extrap `13.6431134469`
     - `ridge_log_linear`：interp `15.2156885200` / extrap `19.3154286214`
     - `lgbm`：interp `19.2348612416` / extrap `21.3686219641`
  4. 額外 GO 驗證：將 `F:\nldm-ann-work\m1_tier2\ref_copy\E2.jsonl` 併入 `F:\nldm-ann-work\m1_with_refcopy` 執行 `summary`，同樣輸出 **`M1 SUMMARY PASS`**（`runs_rechecked=1321`，`clipped_predictions=0`）。
```text
=== V-X7 summary.json comparison ===
Old keys: ['clipped_predictions', 'problems', 'runs_rechecked', 'table']
New keys: ['clipped_predictions', 'problems', 'runs_rechecked', 'table', 'table_e2_equal_valvt', 'table_e2_equal_valvt_per_fold']
New problems: []
New runs_rechecked: 1317
New clipped_predictions: []
Old table rows: 54, New table rows: 54
New table_e2_equal_valvt rows: 18
New table_e2_equal_valvt_per_fold rows: 36
Table row-by-row mismatches (rtol=1e-12, atol=1e-15): 0
Max absolute diff: 0.000e+00 at None
Max relative diff: 0.000e+00 at None

=== Independent hand-recomputation from raw E2.jsonl (primary scope) ===

Method: ridge_log_quad (records=20)
  fold=SLVT (extrapolation): LVT=8.124494(n=3), SRAM=8.288584(n=2) -> hand=8.2065392889, table=8.2065392889 (valvt_count=2), |diff|=1.609e-12
  fold=SRAM (extrapolation): LVT=18.987176(n=2), SLVT=19.172199(n=3) -> hand=19.0796876050, table=19.0796876050 (valvt_count=2), |diff|=3.446e-11
  fold=LVT  (interpolation): SLVT=7.566370(n=3), SRAM=7.583754(n=2) -> hand=7.5750618728, table=7.5750618728 (valvt_count=2), |diff|=4.995e-11
  fold=RVT  (interpolation): SLVT=9.207843(n=3), SRAM=9.719298(n=2) -> hand=9.4635701559, table=9.4635701559 (valvt_count=2), |diff|=6.592e-12
  REGIME=extrapolation: hand=13.6431134469, table=13.6431134469, |diff|=3.357e-11
  REGIME=interpolation: hand=8.5193160144, table=8.5193160144, |diff|=2.173e-11

Method: ridge_log_linear (records=20)
  fold=SLVT (extrapolation): LVT=13.544390(n=3), SRAM=13.585498(n=2) -> hand=13.5649441935, table=13.5649441935 (valvt_count=2), |diff|=2.947e-11
  fold=SRAM (extrapolation): LVT=25.092479(n=2), SLVT=25.039347(n=3) -> hand=25.0659130493, table=25.0659130493 (valvt_count=2), |diff|=4.382e-11
  fold=LVT  (interpolation): SLVT=13.726911(n=3), SRAM=13.796272(n=2) -> hand=13.7615912239, table=13.7615912239 (valvt_count=2), |diff|=4.030e-11
  fold=RVT  (interpolation): SLVT=16.686099(n=3), SRAM=16.653473(n=2) -> hand=16.6697858162, table=16.6697858162 (valvt_count=2), |diff|=8.409e-12
  REGIME=extrapolation: hand=19.3154286214, table=19.3154286214, |diff|=7.176e-12
  REGIME=interpolation: hand=15.2156885200, table=15.2156885200, |diff|=2.564e-11

Method: lgbm (records=20)
  fold=SLVT (extrapolation): LVT=11.104738(n=3), SRAM=11.106229(n=2) -> hand=11.1054830643, table=11.1054830643 (valvt_count=2), |diff|=9.519e-12
  fold=SRAM (extrapolation): LVT=35.134507(n=2), SLVT=28.129015(n=3) -> hand=31.6317608639, table=31.6317608639 (valvt_count=2), |diff|=1.970e-11
  fold=LVT  (interpolation): SLVT=19.232163(n=3), SRAM=19.240374(n=2) -> hand=19.2362684600, table=19.2362684600 (valvt_count=2), |diff|=4.332e-11
  fold=RVT  (interpolation): SLVT=19.235936(n=3), SRAM=19.230972(n=2) -> hand=19.2334540232, table=19.2334540232 (valvt_count=2), |diff|=3.848e-12
  REGIME=extrapolation: hand=21.3686219641, table=21.3686219641, |diff|=5.095e-12
  REGIME=interpolation: hand=19.2348612416, table=19.2348612416, |diff|=1.974e-11
```
- **說明**：與主張完全相符，舊表逐位元不變且新增等權表手算精確吻合。

---

## 附錄：各驗證組完整逐條原始報告

# 附錄 A：第一節程式與 GPU 測試（Worker 2：`V-X1..V-X6, V-X8, V-X9`）

# Worker 2 驗證報告：Pytest 與 GPU Trainer（`V-X1`–`V-X6`, `V-X8`, `V-X9`）

- 驗證時間：2026-12-17（桌機 `nldm-v4` 環境，`F:\ana\envs\nldm-v4\python.exe`，`torch 2.14.1+cu126`，`NVIDIA GeForce GTX 1070` 8GB）
- Repo 路徑：`C:\Users\User\claude_project\nldm-ann`（全程嚴格唯讀；`HEAD = d3cf6331383ac42ed8bbae8855dfc45b3c39207f`，`git diff` 為 0 行）
- 暫存輸出與腳本位置：`F:\nldm-ann-work\verify_2026-12-17\`

---

[V-X1] PASS
證據：
- 執行指令：
  `F:\ana\envs\nldm-v4\python.exe -m pytest -q tests/test_plan_v4_m1.py tests/test_plan_v4_metrics.py tests/test_plan_v4_train.py tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py`
- 輸出結果：`101 passed in 533.00s (0:08:53)`，`EXIT=0`。
- Git 差異對帳（`git log --oneline bf8247b..HEAD` 與 `git diff bf8247b..HEAD -- tests/`）：
  - 受審 commit `bf8247b`（`docs/review/AGY_VERIFY_FABLE_REVIEW_2026-12-17.md:19,52`）：**88 passed**（對照 12/14 的 80 passed，於 `bf8247b` 新增 8 個測試）。
  - `bf8247b..8912150`（`feat(plan-v4): M1-06 ref_copy`）：於 `tests/test_plan_v4_m1.py` 新增 **2** 個測試函數（無 `@pytest.mark.parametrize`）：
    1. `test_ref_copy_is_reference_vt_delay_and_ignores_heldout_labels`
    2. `test_summary_treats_ref_copy_as_optional_but_complete_when_present`
  - `8912150..d3cf633`（`feat(plan-v4): M1-05 Ridge+`）：於 `tests/test_plan_v4_m1.py` 新增 **11** 個測試函數（無 `@pytest.mark.parametrize`）：
    1. `test_ridgeplus_restore_roundtrip_and_zero_residual`
    2. `test_ridgeplus_reference_hook_matches_independent_merge`
    3. `test_ridgeplus_e2_runs_scopes_seeds_and_unmatched_rows`
    4. `test_ridgeplus_heldout_labels_and_other_test_rows_do_not_matter`
    5. `test_ridgeplus_stage2_refits_on_train_plus_validation`
    6. `test_ridgeplus_recovers_log_linear_vt_law`
    7. `test_ridgeplus_b_equals_c_at_tiny_alpha`
    8. `test_ridgeplus_zero_residual_equals_ref_copy`
    9. `test_ridgeplus_val_only_never_touches_test`
    10. `test_ridgeplus_test_gate`
    11. `test_per_type_runs_extension_keeps_ridge_results`
  - 總數核對：`88 + 2 + 11 = 101 == 101 passed`（完全吻合）。
說明：5 個 `plan_v4` 測試檔（含 `ref_copy` 與 `ridgeplus` 新增測試）在桌機 `nldm-v4` 環境全數通過，測試數量與 `bf8247b..HEAD` 逐 commit 新增數精確一致。

---

[V-X2] PASS
證據：
- 單項凍結檔檢查：
  `F:\ana\envs\nldm-v4\python.exe -m pytest -q tests/test_cached_pipeline.py::test_frozen_sources_and_baseline_untouched`
  → `1 passed in 5.51s`（`EXIT_FROZEN=0`）。
- 完整 `tests/test_cached_pipeline.py`：
  `F:\ana\envs\nldm-v4\python.exe -m pytest -q tests/test_cached_pipeline.py`
  → `5 passed in 57.66s`（`EXIT_ALL=0`）。
說明：6 個凍結原始檔與基準測試均未受影響，完整快取管線測試全數通過。

---

[V-X3] PASS
證據：
- 於 `F:\nldm-ann-work\verify_2026-12-17\repo_copy\` 建立輕量複本（僅複製 `src/`、`scripts/`、`tests/`、`pytest.ini`）。
- 僅修改複本 `repo_copy\src\plan_v4_train.py` 第 421 行（在 `test_idx = ...` 後加入 `train_idx = np.concatenate([train_idx, test_idx])`）。
- 以 `repo_copy` 為工作目錄執行確認載入與測試，完整紀錄存於 `F:\nldm-ann-work\verify_2026-12-17\V_X3_fail.log`：
  - 模組載入確認：`F:\nldm-ann-work\verify_2026-12-17\repo_copy\src\plan_v4_train.py`
  - Pytest 結果：`PYTEST_EXIT=1`，`2 failed, 21 deselected in 16.04s`：
    - `FAILED tests/test_plan_v4_train.py::test_test_labels_never_reach_training[_e2_cache-11] - AssertionError: mlp.net.0.weight`（clean `train_micro_MAE=0.2059` vs poisoned `train_micro_MAE=4164.3957`、`best_epoch` 由 `6` 變為 `3`）
    - `FAILED tests/test_plan_v4_train.py::test_test_labels_never_reach_training[_build_synthetic_cache-11] - AssertionError: mlp.net.0.weight`（clean `train_micro_MAE=1.0077` vs poisoned `train_micro_MAE=4349.4766`、`best_epoch` 由 `3` 變為 `6`）
- 測試完成後已立即刪除 `F:\nldm-ann-work\verify_2026-12-17\repo_copy`（確認 `REPO_COPY_EXISTS=False`），且原 repo `git diff` 為 0 行。
說明：陰性對照成功驗證「test 標籤下毒」測試在 E2 與 E1 兩種情況下皆會確實失敗並抓出洩漏，並非永遠通過的空測試。（註：`V_X3_fail.log` 的 traceback 檔名顯示原路徑係因複製時連帶複製了舊的 `tests/__pycache__/*.pyc` 內嵌 `co_filename`，實際載入與執行對象確為 `repo_copy\src\plan_v4_train.py`，且原 repo 完全未動。）

---

[V-X4] PASS
證據：
- 執行 GPU 訓練指令（與 12/14 冒煙參數一致）：
  `F:\ana\envs\nldm-v4\python.exe src/plan_v4_train.py --cache-dir F:\nldm-ann-work\data\cache\plan_v4 --manifest experiments/plan_v4/manifests/E2_LVT.json --types INV --seed 11 --epochs 30 --patience 5 --out F:\nldm-ann-work\verify_2026-12-17\E2_LVT_INV_s11`（`EXIT=0`，`total=6.27s`，`vram=41.43MiB`）。
- 驗證腳本：`F:\nldm-ann-work\verify_2026-12-17\check_vx4.py`（讀取 `test_pred.npz`、快取 `features_79ae211cec38_cd58daca32de_index.parquet` 僅投影 `["cell_base", "vt_class"]`、與 `_target.npy`，呼叫 `plan_v4_metrics.micro_macro_metrics_v4(frame, floor_ps=NEAR_ZERO_PS)`）：
  - `npz keys`: `['rows', 'y_true', 'pred_ps']`
  - `len(rows) = 3234 == n_test_rows (3234)`（`match=True`）
  - `len(np.unique(rows)) = 3234`（無重複）
  - `set(index["vt_class"].iloc[rows]) = {'LVT'}`（全屬 `LVT`）
  - `np.array_equal(y_true, target[rows]) = True`
  - 重算與 `metrics.json` 比對（所有項目相對誤差皆為 `0.000e+00 < 1e-9`）：
    - `macro.MAE`: 重算 `21.458560193585360` vs 報告 `21.458560193585360`（`rel=0.000e+00`）
    - `macro.RMSE`: 重算 `28.457694393470536` vs 報告 `28.457694393470536`（`rel=0.000e+00`）
    - `macro.R2`: 重算 `0.793723433852642` vs 報告 `0.793723433852642`（`rel=0.000e+00`）
    - `macro.P99RE_pct`: 重算 `505.987761123627706` vs 報告 `505.987761123627706`（`rel=0.000e+00`）
    - `micro.MAE`: 重算 `21.458560193585360` vs 報告 `21.458560193585360`（`rel=0.000e+00`）
    - `micro.RMSE`: 重算 `29.751109177770299` vs 報告 `29.751109177770299`（`rel=0.000e+00`）
    - `micro.R2`: 重算 `0.796284830356282` vs 報告 `0.796284830356282`（`rel=0.000e+00`）
    - `micro.P99RE_pct`: 重算 `562.072416618866100` vs 報告 `562.072416618866100`（`rel=0.000e+00`）
    - 其餘 `P50RE_pct`、`P90RE_pct`、`MAPE_pct`、`max_abs_error`（macro 與 micro）亦全為 `rel=0.000e+00`。
說明：`test_pred.npz` 完整且精確地足以從特徵快取重算出 `metrics.json` 中的全部 test 指標。

---

[V-X5] PASS
證據：
以同一 `E2_LVT.json`、`--types INV`、`--seed 11` 分別執行三組（stdout 與 stderr 分開擷取）：
- `(a)` 預設預算（`--epochs 200 --patience 20 --micro-batch 8192`，輸出 `F:\nldm-ann-work\verify_2026-12-17\E2_LVT_INV_s11_b200`，`EXIT=0`）：
  - `best_epoch = 52`，`epochs_run = 72`，`epochs_run >= epochs` 為 `False`（`72 < 200`）
  - `stage1_hit_epoch_cap = false`（相符）
  - `V_X5_a.stderr.log`：空檔（無 `[WARN]`）
  - `V_X5_a.stdout.log`：`[DONE] types=['INV'] tf=zscore seed=11 epochs=72 best_epoch=52 refit=52 floored=0 train_micro_R2=0.870822 train_micro_MAE=20.5513 val_macro_MAE=16.6197 val_macro_P99RE=488.93% val_neg_MAE=6.223970024836206 (n=12) sec/ep=0.0157 vram=41.43MiB total=7.42s`
- `(b)` M0-03r 預算（`--epochs 3000 --patience 150 --micro-batch 1024`，輸出 `F:\nldm-ann-work\verify_2026-12-17\E2_LVT_INV_s11_b3000`，`EXIT=0`）：
  - `best_epoch = 8`，`epochs_run = 158`，`epochs_run >= epochs` 為 `False`（`158 < 3000`）
  - `stage1_hit_epoch_cap = false`（相符）
  - `V_X5_b.stderr.log`：空檔（無 `[WARN]`）
  - `V_X5_b.stdout.log`：`[DONE] types=['INV'] tf=zscore seed=11 epochs=158 best_epoch=8 refit=8 floored=0 train_micro_R2=0.865530 train_micro_MAE=21.1933 val_macro_MAE=14.4447 val_macro_P99RE=344.24% val_neg_MAE=7.858861896893113 (n=12) sec/ep=0.0241 vram=28.62MiB total=10.05s`
- `(c)` 強制撞上限驗證（因 `(a)` 與 `(b)` 皆提前早停，加跑 `--epochs 5 --patience 20 --micro-batch 8192`，輸出 `F:\nldm-ann-work\verify_2026-12-17\E2_LVT_INV_s11_cap5`，`EXIT=0`）：
  - `best_epoch = 5`，`epochs_run = 5`，`epochs_run >= epochs` 為 `True`（`5 >= 5`）
  - `stage1_hit_epoch_cap = true`（相符）
  - `V_X5_c.stderr.log`：`[WARN] stage 1 used all 5 epochs without early stopping (best_epoch=5); not converged under this budget`
說明：三組測試中 `stage1_hit_epoch_cap` 皆嚴格等於 `epochs_run >= epochs`（對應 `src/plan_v4_train.py:631,710-716`），且在撞上限時 stderr 確實印出 `[WARN]`，未撞上限時 stderr 保持乾淨。

---

[V-X6] PASS
證據：
1. 錯誤 seed 攔截（`E1_seed11_r50.json --types INV --seed 23 --out F:\nldm-ann-work\verify_2026-12-17\E1_bad_seed`）：
   - 結束碼：`BAD_SEED_EXIT=1`
   - stderr（`F:\nldm-ann-work\verify_2026-12-17\V_X6_bad.stderr.log`，`src/plan_v4_train.py:391`）：
     `ValueError: --seed 23 does not match manifest split_seed 11 (E1_seed11_r50.json); use the seed the manifest was built for`
2. 正確 seed 放行（`E1_seed11_r50.json --types INV --seed 11 --epochs 10 --patience 5 --out F:\nldm-ann-work\verify_2026-12-17\E1_ok_seed`）：
   - 結束碼：`VX6OK_EXIT=0`
   - stdout：`[DONE] types=['INV'] tf=zscore seed=11 epochs=10 best_epoch=10 refit=off floored=1 train_micro_R2=0.140136 train_micro_MAE=50.6039 val_macro_MAE=55.3457 val_macro_P99RE=857.64% val_neg_MAE=57.197632054125116 (n=1) sec/ep=0.0289 vram=34.98MiB total=38.29s`
3. 掃描 `docs/`、`scripts/` 與 `experiments/plan_v4/m0/`（腳本：`F:\nldm-ann-work\verify_2026-12-17\scan_vx6.py`）：
   - **`docs/` 中所有 `plan_v4_train.py` CLI 指令（共 5 處，全數一致）**：
     1. `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md:256`：`--manifest experiments/plan_v4/manifests/E2_LVT.json`（無 `split_seed`）、`--seed 11` → 一致（E2 不適用 `split_seed`）
     2. `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md:269`（M0-04）：`--manifest experiments/plan_v4/manifests/E1_seed11_r50.json`（`split_seed=11`）、`--seed 11` → 一致
     3. `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md:311`（M0-03）：`--manifest experiments/plan_v4/manifests/E1_seed11_r50.json`（`split_seed=11`）、`--seed 11` → 一致
     4. `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md:370`（M0-03r）：`--manifest experiments/plan_v4/manifests/E1_seed11_r50.json`（`split_seed=11`）、`--seed 11` → 一致
     5. `docs/review/PLAN_v4_REVISION_VERIFY_RESULT_agy_2026-12-14.md:431`（12/14 冒煙）：`--manifest experiments/plan_v4/manifests/E2_LVT.json`（無 `split_seed`）、`--seed 11` → 一致
   - **`scripts/` 中呼叫 `plan_v4_train.py` 的指令**：0 處（僅 `scripts/plan_v4_m1.py:58,333,728` 以 Python `import` 引入 `resolve_cache_stem` 與 `select_columns`）。
   - **`experiments/plan_v4/m0/` 歷史紀錄（共 31 份 `config.json`）**：
     - `M0-03`（5 types × 3 target transforms = 15 份）：全為 `E1_seed11_r50.json`（`split_seed=11`）配 `seed=11` → 一致
     - `M0-03r`（5 types × 3 target transforms = 15 份）：全為 `E1_seed11_r50.json`（`split_seed=11`）配 `seed=11` → 一致
     - `M0-04`（1 份）：`E1_seed11_r50.json`（`split_seed=11`）配 `seed=11` → 一致
說明：`split_seed` 防呆檢查對錯誤 seed 確實拋出含 `split_seed` 的 `ValueError`，對正確 seed 正常運作，且 repo 既有文件、腳本與已完成之 M0 歷史執行紀錄均無任何不一致之處。

---

[V-X8] PASS
證據：
驗證腳本 `F:\nldm-ann-work\verify_2026-12-17\check_vx8.py` 讀取 `experiments/plan_v4/m1/lgbm/E2.jsonl`（20 筆紀錄中 SRAM 折佔 5 筆）、`experiments/plan_v4/manifests/E2_SRAM.json`（`reference_vt="RVT"`，`heldout_vt="SRAM"`）、`src/plan_v4_splits.py:171-176`（`validation_vt`）與 `experiments/plan_v4/m1/summary.json:91-103`：
- `lgbm` SRAM 折（`primary` scope）各 seed 數值：
  - `seed=11`（`computed_seed=11`，`val_vt=SLVT`）：`28.129014893862404`
  - `seed=23`（`computed_seed=23`，`val_vt=LVT`）：`35.134506833898186`
  - `seed=37`（`computed_seed=11`，`val_vt=SLVT`）：`28.129014893862404`
  - `seed=53`（`computed_seed=23`，`val_vt=LVT`）：`35.134506833898186`
  - `seed=71`（`computed_seed=11`，`val_vt=SLVT`）：`28.129014893862404`
- 兩個驗證 VT 各自的 `macro_MAE`：
  - `val_vt=SLVT`（n=3，seeds 11/37/71）：`28.1290148939` → 四捨五入 **`28.13`**（對照審查者 `28.13`）
  - `val_vt=LVT`（n=2，seeds 23/53）：`35.1345068339` → 四捨五入 **`35.13`**（對照審查者 `35.13`）
- 兩種平均方式對照：
  - 現行 3:2（5 seed 平均）：`(3 × 28.129014893862404 + 2 × 35.134506833898186) / 5 = 30.9312116699` → 四捨五入 **`30.93`**（對照審查者 `30.93`）
  - 驗證 VT 等權（1:1 平均）：`(28.129014893862404 + 35.134506833898186) / 2 = 31.6317608639` → 四捨五入 **`31.63`**（對照審查者 `31.63`）
  - 差值（等權 − 3:2）：`+0.7005491940 ps`。
- 與 `experiments/plan_v4/m1/summary.json:91-103` 交叉驗證：
  - `SLVT` 折 3:2 平均 = `11.1053339726`（`val_vt=LVT` n=3 為 `11.1047376058`；`val_vt=SRAM` n=2 為 `11.1062285228`；等權 = `11.1054830643`）。
  - 外插雙折（SLVT 與 SRAM）3:2 平均 = `(11.1053339726 + 30.9312116699) / 2 = 21.0182728212`，與 `summary.json:93` 的 `macro_MAE: 21.0182728212` 逐位完全一致；若改用等權則為 `21.3686219641`（`+0.3503491429 ps`）。
說明：審查者引用的四個數字（`28.13`、`35.13`、`30.93`、`31.63`）與原始資料及 `summary.json` 完全吻合，E2 `macro_MAE` 現行確實為 3:2 驗證 VT 加權。

---

[V-X9] PASS
證據：
比對 12/14 舊冒煙結果（`F:\nldm-ann-work\smoke\E2_LVT_INV_s11\`，commit `060ab48c480397d1020c81fe39a629f1d4040700`）與 12/17 重跑結果（`F:\nldm-ann-work\verify_2026-12-17\E2_LVT_INV_s11\`，HEAD `d3cf6331383ac42ed8bbae8855dfc45b3c39207f`），驗證腳本 `F:\nldm-ann-work\verify_2026-12-17\check_vx4.py`：
- `metrics.json` 比對：
  - `best_epoch`：舊 `19` vs 新 `19`（一致）
  - `epochs_run`：舊 `24` vs 新 `24`（一致）
  - `refit.epochs`：舊 `19` vs 新 `19`（一致）
  - `test.macro.MAE`：舊 `21.458560193585360` vs 新 `21.458560193585360`（絕對差 `0.000e+00`，相對誤差 `0.000e+00 < 1e-3`，逐位元相同）
  - `test.micro.MAE`：舊 `21.458560193585360` vs 新 `21.458560193585360`（相對誤差 `0.000e+00`）
  - `n_train_rows / n_val_rows / n_test_rows`：舊新皆為 `6468 / 3234 / 3234`
- `config.json` 新增可重現性欄位核對：
  - `manifest_sha256`：`deb1822052bbb1db7df9c18ee259c5af0586db5ea044fe3f8bac321d1abdc557`（與 `experiments/plan_v4/manifests/E2_LVT.json` 實算 SHA-256 完全一致）
  - `torch_version`：`2.14.1+cu126`
  - `cuda_device_name`：`NVIDIA GeForce GTX 1070`
說明：新版 `src/plan_v4_train.py` 未改變既有訓練與 refit 行為（數值在同張 GTX 1070 上達到逐位元重現），且 `config.json` 三項新增欄位均正確寫入。

---

## 總結（Worker 2 範圍）

- 總項目數：8 項（`V-X1`、`V-X2`、`V-X3`、`V-X4`、`V-X5`、`V-X6`、`V-X8`、`V-X9`）
- **PASS：8 項** / **FAIL：0 項** / **待確認：0 項**
- 原 repo 完整性確認：`C:\Users\User\claude_project\nldm-ann` 之 `git diff` 為 0 行，`repo_copy` 已確認刪除。


---

# 附錄 B：第二節資料主張、第三節文件一致性與第五節補充（Worker 3：`V-F1..V-F7, V-D1..V-D6`）

# Worker 3 驗證報告：桌機資料主張（V-F1–V-F7）、計畫文件一致性（V-D1–V-D6）與補充意見（第五節）

- **驗證角色**：Worker 3（Desktop Data and Plan Consistency Verifier）
- **驗證日期**：2026-12-17
- **目標倉庫**：`C:\Users\User\claude_project\nldm-ann`（唯讀，零修改；`git status --short` 零已追蹤檔變更，僅原有未追蹤 `experiments/plan_v4/m1_smoke/`）
- **受審基準與現行 HEAD**：清單受審 commit 為 `44a0dd5`（文件）、`bf8247b`（程式）；截至本次驗證，分支 `plan-v4` 之 HEAD 為 `d3cf633`（經 `6663b35`、`c4c7846`、`486fa88`、`ca20b4f`、`e7ce87b`、`ad424a2`、`8912150`、`d3cf633`）。第三節逐條以 `44a0dd5` 判定，同時完整註明至 `d3cf633` 之演變與新增差異。
- **執行環境與產物**：`F:\ana\envs\nldm-v4\python.exe`、桌機快取 `F:\nldm-ann-work\data\cache\plan_v4`（stem `features_79ae211cec38_cd58daca32de`）、M1 預測檔 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\`；所有輔助腳本與紀錄存於 `F:\nldm-ann-work\verify_2026-12-17\`（`verify_vf_non5.py`、`vf_non5.log`、`check_vf5.py`、`vf5.log`、`vf5_details.csv`、`PLAN_44a0dd5.md`、`TRACKER_44a0dd5.md`）。
- **聲明**：本報告不代使用者決定第六節任何待決事項，亦未執行 `--open-test`。

---

## 總覽統計

| 區段 | 條數 | PASS | FAIL | 待確認 | FAIL 編號 |
|---|---:|---:|---:|---:|---|
| 二、審查者事實主張複核（`V-F1`–`V-F7`） | 7 | 6 | 1 | 0 | `V-F1`（跨 scope 混比：`3.47/5.84` 為 `primary`，同 `common_ratio_sensitivity` 應為 `3.50/5.89`） |
| 三、計畫文件一致性（`V-D1`–`V-D6`） | 6 | 4 | 2 | 0 | `V-D2`（S1–S11 與 REVISION 及專班範圍多處矛盾）、`V-D6`（`44a0dd5` 與 `d3cf633` 皆存在前置漏列／過時矛盾） |
| **合計** | **13** | **10** | **3** | **0** | **`V-F1`、`V-D2`、`V-D6`** |

---

## 二、審查者的事實主張複核（`V-F1`–`V-F7`）

### [V-F1] FAIL
**證據**：
直接讀取 `experiments/plan_v4/m1/summary.json`（L622–677, L706–733）與 `experiments/plan_v4/m1/summary.md`（L53–56, L59–60），並由 `F:\nldm-ann-work\verify_2026-12-17\verify_vf_non5.py`（見 `vf_non5.log` L4–12）核對：

| method | scope | regime | macro_MAE (ps) | micro_MAE (ps) | macro_P99RE (%) |
|---|---|---|---:|---:|---:|
| `vt_ratio` | `primary` (163 cells) | interpolation | **3.472521** | 3.268961 | 52.1352 |
| `vt_ratio` | `primary` (163 cells) | extrapolation | **5.836503** | 6.180946 | 126.9476 |
| `vt_ratio` | `common_ratio_sensitivity` (155 cells) | interpolation | **3.497709** | 3.271302 | 51.5171 |
| `vt_ratio` | `common_ratio_sensitivity` (155 cells) | extrapolation | **5.894062** | 6.189221 | 126.1528 |
| `vt_ratio_sens_two_per_family` | `common_ratio_sensitivity` (155 cells) | interpolation | **3.215127** | 2.979219 | 51.7231 |
| `vt_ratio_sens_two_per_family` | `common_ratio_sensitivity` (155 cells) | extrapolation | **5.254352** | 5.264402 | 128.7835 |

- **同一 `common_ratio_sensitivity` scope 下真實降幅**：
  - 內插：`3.497709 → 3.215127 ps`（四捨五入 **`3.50 → 3.22 ps`**），差值 **`-0.282582 ps`（`-8.08%`）**。
  - 外插：`5.894062 → 5.254352 ps`（四捨五入 **`5.89 → 5.25 ps`**），差值 **`-0.639710 ps`（`-10.85%`）**。
- **跨 scope 混比差值**（`primary` 的 `vt_ratio` 減 `common_ratio_sensitivity` 的 `two_per_family`）：
  - 內插：`3.472521 - 3.215127 = 0.257394 ps`（約 `0.25 ps`）；外插：`5.836503 - 5.254352 = 0.582151 ps`（約 `0.59 ps`）。

**說明**：
`docs/review/FABLE_REVIEW_E2_DESIGN_2026-12-16.md` L274 宣稱：「`vt_ratio` 用 4 顆校準 cell 得到 3.47／5.84 ps。校準加到每 family 2 顆（共 8 顆）只降到 3.22／5.25（summary.md L53–60；這兩組的 scope 都是 `common_ratio_sensitivity`，可互比）。」該處**明確將 `vt_ratio` 的 `primary` scope（L55–56：`3.4725 / 5.8365`）誤植為 `common_ratio_sensitivity` scope（L53–54：`3.4977 / 5.8941`）**，與 `vt_ratio_sens_two_per_family` 發生跨 scope 混比。更關鍵的是，`EXPERIMENT_PLAN.md` S6（`44a0dd5` L24 與 `HEAD` L74）亦承襲此跨 scope 相減，寫成「與校準 cell 4→8 顆的收益 `0.25／0.59 ps` 同量級」，實應更正為同 scope 下的 **`3.50／5.89 → 3.22／5.25 ps`（收益 `0.28／0.64 ps`、`-8.08%／-10.85%`）**。定性結論（校準 cell 翻倍後收益有限）仍成立，但數值與 scope 敘述不符，判 **FAIL**。

---

### [V-F2] PASS
**證據**：
從 `experiments/plan_v4/m1/ridge_log_quad/E2.jsonl` 讀取 20 筆紀錄，並逐一與 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\ridge_log_quad\per_cell\E2_*_s*.csv`（163 顆 `primary` cell 平均）核對，全部 20 筆誤差 `< 1e-9`（見 `vf_non5.log` L15–30）：

| Held-out VT (Regime) | Val VT A（3 seeds: 11/37/71） | Val VT B（2 seeds: 23/53） | 現行 3:2 平均 (ps) | 等權 1:1 平均 (ps) | 四捨五入 (3:2 / 1:1) |
|---|---:|---:|---:|---:|---|
| `SLVT` (extrapolation) | `LVT`: 8.124494 | `SRAM`: 8.288584 | **8.190130** | **8.206539** | `8.19` / `8.21` |
| `LVT` (interpolation) | `SLVT`: 7.566370 | `SRAM`: 7.583754 | **7.573323** | **7.575062** | `7.57` / `7.58` |
| `RVT` (interpolation) | `SLVT`: 9.207843 | `SRAM`: 9.719298 | **9.412425** | **9.463570** | `9.41` / `9.46` |
| `SRAM` (extrapolation) | `SLVT`: 19.172199 | `LVT`: 18.987176 | **19.098190** | **19.079688** | `19.10` / `19.08` |
| **內插平均 (LVT, RVT)** | — | — | **8.492874** | **8.519316** | `8.49` / `8.52` |
| **外插平均 (SLVT, SRAM)** | — | — | **13.644160** | **13.643113** | `13.64` / `13.64` |

**說明**：
3:2 現行口徑逐折四捨五入為 SLVT `8.19`、LVT `7.57`、RVT `9.41`、SRAM `19.10`，與主張及 `M1RES` 表 4.2（L138–141）完全吻合；且不論採 3:2 還是 1:1 等權口徑，`SLVT (8.19/8.21) < RVT (9.41/9.46) << SRAM (19.10/19.08)` 皆成立，外插平均 `13.64 ps` 確由 SRAM 單折拉高。判 **PASS**。

---

### [V-F3] PASS
**證據**：
從 `experiments/plan_v4/m1/summary.json`（L427–453, L483–509）與 `summary.md`（L39–40, L43–44）直接讀取 `ridge_log_quad` E2 數據（見 `vf_non5.log` L33–41）：

| Regime | `primary` (163 cells) | `all` (167 cells) | 絕對差 (`all − primary`) | 相對差 `(all − primary) / primary` | 相對差 `(all − primary) / all` |
|---|---:|---:|---:|---:|---:|
| interpolation | **8.492874 ps** | **8.830355 ps** | +0.337481 ps | **+3.9737%** | +3.8218% |
| extrapolation | **13.644160 ps** | **14.069356 ps** | +0.425196 ps | **+3.1163%** | +3.0221% |

**說明**：
`primary` 與 `all` 兩 scope 在內插與外插的相對差分別為 `3.97%`（`3.82%`）與 `3.12%`（`3.02%`），皆嚴格落於審查者所稱「差 3–4%」區間內。判 **PASS**。

---

### [V-F4] PASS
**證據**：
核對 `experiments/plan_v4/m1/summary.json`、`summary.md`、`vt_ratio/E2.jsonl`、`ridge_log_quad/E2.jsonl` 與 `docs/RESULTS_PLAN_v4_M1_BASELINES_ANALYSIS_2026-12-11.md` 表 4.2（L134–141）（見 `vf_non5.log` L44–57）：
- `vt_ratio`（`primary`、extrapolation）：`summary.json` L656 = **`126.947557%`**（`summary.md` L55 = `126.9476%`），四捨五入至小數 1 位為 **`126.9%`**（逐折：`SLVT = 219.560941%`、`SRAM = 34.334173%`，兩折平均 = `126.947557%`）。
- `ridge_log_quad`（`primary`、extrapolation）：`summary.json` L488 = **`108.010406%`**（`summary.md` L43 = `108.0104%`），四捨五入至小數 1 位為 **`108.0%`**（逐折 3:2：`SLVT = 139.890164%`、`SRAM = 76.130648%`；1:1：`SLVT = 139.579334%`、`SRAM = 76.072761%`）。
- `vt_ratio` SLVT 折（`primary`）：`vt_ratio/E2.jsonl` = **`219.560941%`**，與 `M1RES` 表 4.2 L136 的 **`219.56%`** 完全一致。
- 附對照（內插 `primary`）：`vt_ratio` = `52.135171%`（LVT `67.47%` / RVT `36.80%`），`ridge_log_quad` = `45.261299%`（LVT `51.52%` / RVT `39.01%`）。

**說明**：
所有數值在 `summary.json`、`summary.md`、`E2.jsonl` 與 `M1RES` 表 4.2 間完全一致。判 **PASS**。

---

### [V-F5] PASS（強烈支持，並揭露 `E2_SRAM s23` 連動欠擬合例外機制）
**證據**：
執行輕記憶體腳本 `F:\nldm-ann-work\verify_2026-12-17\check_vf5.py`（僅讀取 `_index.parquet` 之 `POINT_KEY + ["vt_class"]` 共 11 欄並於建完 uint64 雜湊後立即釋放 DataFrame），對 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\lgbm\E2_*_s*.npz` 全 20 檔進行逐點比對（完整輸出見 `vf5.log` 與 `vf5_details.csv`）。先確認同一 `(fold, valvt)` 群組之 `.npz` 逐位元完全相同（`11==37==71`，`23==53`）。

#### 1. E2 四折 × 兩組驗證 VT 詳細數值（`primary` 163 cells 與 `all_matched`）

| Fold (Ref VT) | Seed (`valvt`) | 比較對象 `y_target` | `primary` macro MAE (ps) | `primary` micro MAE (ps) | `all_matched` macro / micro (ps) | `|pred − nb| < 2 ps` 比例 | 對照 `MAE(y_true, nb)` macro / micro (ps) |
|---|---|---|---:|---:|---:|---:|---:|
| **`SLVT`** (RVT) | `s11` (`LVT`) | `y_true` (SLVT) | 11.1047 | 11.9623 | 11.1176 / 11.9602 | — | — |
| `SLVT` | `s11` (`LVT`) | **最近訓練 VT `LVT`** | **0.2114** | **0.2111** | **0.2130 / 0.2111** | **99.8%** (`<0.5ps`: 89.8%) | 11.1014 / 11.9613 |
| `SLVT` | `s11` (`LVT`) | `RVT` (ref) | 19.2353 | 20.9069 | 19.2362 / 20.9004 | 1.2% | 30.3048 / 32.8458 |
| `SLVT` | `s23` (`SRAM`) | `y_true` (SLVT) | 11.1062 | 11.9639 | 11.1191 / 11.9619 | — | — |
| `SLVT` | `s23` (`SRAM`) | **最近訓練 VT `LVT`** | **0.3514** | **0.3644** | **0.3532 / 0.3643** | **99.1%** (`<0.5ps`: 76.1%) | 11.1014 / 11.9613 |
| **`LVT`** (RVT) | `s11` (`SLVT`) | `y_true` (LVT) | 19.2322 | 20.9019 | 19.2337 / 20.8955 | — | — |
| `LVT` | `s11` (`SLVT`) | 左鄰 `SLVT` | 30.3025 | 32.8411 | 30.3169 / 32.8326 | 0.3% | 11.1014 / 11.9613 |
| `LVT` | `s11` (`SLVT`) | **右鄰 `RVT` (ref)** | **0.3847** | **0.3596** | **0.3869 / 0.3597** | **98.6%** (`<0.5ps`: 78.5%) | 19.2336 / 20.9062 |
| `LVT` | `s11` (`SLVT`) | 兩側平均 `mid(SLVT,RVT)` | 15.1511 | 16.4187 | 15.1585 / 16.4144 | 2.2% | 4.0881 / 4.4876 |
| `LVT` | `s23` (`SRAM`) | `y_true` (LVT) | 19.2404 | 20.9096 | 19.2419 / 20.9032 | — | — |
| `LVT` | `s23` (`SRAM`) | 左鄰 `SLVT` | 30.3111 | 32.8490 | 30.3255 / 32.8405 | 0.3% | 11.1014 / 11.9613 |
| `LVT` | `s23` (`SRAM`) | **右鄰 `RVT` (ref)** | **0.4824** | **0.4833** | **0.4872 / 0.4838** | **97.6%** (`<0.5ps`: 67.0%) | 19.2336 / 20.9062 |
| `LVT` | `s23` (`SRAM`) | 兩側平均 `mid(SLVT,RVT)` | 15.1592 | 16.4263 | 15.1666 / 16.4221 | 2.3% | 4.0881 / 4.4876 |
| **`RVT`** (LVT) | `s11` (`SLVT`) | `y_true` (RVT) | 19.2359 | 20.9070 | 19.2216 / 20.8966 | — | — |
| `RVT` | `s11` (`SLVT`) | **左鄰 `LVT` (ref)** | **0.2538** | **0.2749** | **0.2582 / 0.2753** | **99.2%** (`<0.5ps`: 85.2%) | 19.2336 / 20.9062 |
| `RVT` | `s11` (`SLVT`) | 右鄰 `SRAM` | 47.3568 | 51.0535 | 47.3521 / 51.0375 | 0.1% | 28.1228 / 30.1472 |
| `RVT` | `s11` (`SLVT`) | 兩側平均 `mid(LVT,SRAM)` | 23.6795 | 25.5272 | 23.6772 / 25.5192 | 0.8% | 4.5395 / 4.7320 |
| `RVT` | `s23` (`SRAM`) | `y_true` (RVT) | 19.2310 | 20.9037 | 19.2167 / 20.8933 | — | — |
| `RVT` | `s23` (`SRAM`) | **左鄰 `LVT` (ref)** | **0.3926** | **0.4944** | **0.3940 / 0.4944** | **98.0%** (`<0.5ps`: 64.4%) | 19.2336 / 20.9062 |
| `RVT` | `s23` (`SRAM`) | 右鄰 `SRAM` | 47.3515 | 51.0503 | 47.3470 / 51.0343 | 0.1% | 28.1228 / 30.1472 |
| `RVT` | `s23` (`SRAM`) | 兩側平均 `mid(LVT,SRAM)` | 23.6745 | 25.5240 | 23.6723 / 25.5160 | 0.9% | 4.5395 / 4.7320 |
| **`SRAM`** (RVT) | `s11` (`SLVT`) | `y_true` (SRAM) | 28.1290 | 30.1528 | 28.1235 / 30.1433 | — | — |
| `SRAM` | `s11` (`SLVT`) | **最近訓練 VT `RVT` (ref)** | **0.2956** | **0.2945** | **0.3017 / 0.2952** | **98.9%** (`<0.5ps`: 84.1%) | 28.1228 / 30.1472 |
| `SRAM` | `s23` (`LVT`) | `y_true` (SRAM) | **35.1345** | **37.9248** | 35.2052 / 37.9151 | — | — |
| `SRAM` | `s23` (`LVT`) | **最近訓練 VT `RVT` (ref)** | **10.0836** | **13.9156** | **10.1186 / 13.9013** | **14.8%** (`<0.5ps`: 4.0%) | 28.1228 / 30.1472 |
| `SRAM` | `s23` (`LVT`) | `LVT` | 13.9150 | 16.2079 | 13.8465 / 16.1954 | 3.0% | 47.3552 / 51.0528 |

#### 2. 總體彙整（`SLVT→LVT`、`LVT→RVT`、`RVT→LVT`、`SRAM→RVT`，3:2 現行 / 1:1 等權）

| Scope | 範圍 | `MAE(pred, y_true)` macro (3:2 / 1:1) | `MAE(pred, y_nb)` macro (3:2 / 1:1) | `MAE(pred, y_true)` micro (3:2 / 1:1) | `MAE(pred, y_nb)` micro (3:2 / 1:1) |
|---|---|---:|---:|---:|---:|
| `primary` | 內插 2 折 (LVT, RVT) | 19.2347 / 19.2349 | **0.3666 / 0.3784** | 20.9054 / 20.9056 | **0.3859 / 0.4030** |
| `primary` | 外插 2 折 (SLVT, SRAM) | 21.0183 / 21.3686 | **2.2391 / 2.7355** | 22.6123 / 23.0009 | **3.0077 / 3.6964** |
| `primary` | **4 折總平均** | **20.1265 / 20.3017** | **1.3028 / 1.5570** | **21.7588 / 21.9533** | **1.6968 / 2.0497** |
| `all_matched` | 內插 2 折 (LVT, RVT) | 19.2283 / 19.2285 | **0.3698 / 0.3816** | 20.8969 / 20.8971 | **0.3861 / 0.4033** |
| `all_matched` | 外插 2 折 (SLVT, SRAM) | 21.0372 / 21.3913 | **2.2488 / 2.7466** | 22.6065 / 22.9951 | **3.0050 / 3.6930** |
| `all_matched` | **4 折總平均** | **20.1327 / 20.3099** | **1.3093 / 1.5641** | **21.7517 / 21.9461** | **1.6956 / 2.0482** |

**說明**：
- **結論：強烈「支持」審查者推測，並補齊最關鍵的例外機制**。
  1. 在全部 8 組相異 `(折, 驗證 VT)` 中，有 **7 組**（`SLVT s11/s23`、`LVT s11/s23`、`RVT s11/s23`、`SRAM s11`）的 `MAE(pred, y_neighbor)` 僅 **`0.2114–0.4824 ps`**（相較 `MAE(pred, y_true)` 高達 `11.11–28.13 ps`），97.6%–99.8% 測試列與單一相鄰訓練 VT 差距 `< 2 ps`，且 `MAE(pred, y_true)` 與直接照抄該鄰近 VT 的誤差 `MAE(y_true, y_neighbor)` 吻合至小數 2 位（差距 `< 0.007 ps`）。在內插折 `LVT`/`RVT`，LightGBM 甚至完全沒有取兩側相鄰 VT 的中點（若取中點 `MAE(y_true, mid)` 僅 `4.09 / 4.54 ps`），而是因離散 `vt_ordinal` 的階梯分裂全部落入單側（`LVT → RVT`、`RVT → LVT`），精確解釋為何兩折 MAE 幾乎對稱等於 `|LVT − RVT| ≈ 19.23 ps`。
  2. **額外重要發現——為何 `E2_SRAM s23`（`valvt = LVT`）是唯一例外（`MAE(pred, y_RVT) = 10.08 ps`、`MAE(pred, y_true) = 35.13 ps`）**：檢查 `lgbm/E2.jsonl` 86 個 type 選出的 `best_iteration`（`vf5.log` L128），其餘 7 組 `best_iteration` 中位數皆達 **`767–1660` 輪**，唯獨 `E2_SRAM s23` 僅 **`26–84` 輪（中位數 `52`）**！原因正是 Stage 1（訓練 `{SLVT, RVT}`、驗證 `LVT`）為全部 8 組中唯一內層為內插的切分：當樹剛學會用 `vt_ordinal` 切開 `SLVT` 與 `RVT` 時，驗證 `LVT` 被分進單側導致誤差反升，迫使早停在第 ~52 輪提前終止；Stage 2 重訓 `{SLVT, LVT, RVT}` 只跑 ~52 輪造成嚴重欠擬合（`mean(pred − y_RVT) = -5.29 ps`），預測值被拉向 `LVT`/`SLVT`，反而比照抄 `RVT`（`28.12 ps`）更差 7 ps。這其實是同一階梯分裂結構性失效在內層驗證引發的次生現象。
- **更嚴謹的檢驗建議**：
  1. **反事實輸入檢驗（最直接因果測試）**：對任一已訓練完成的 LightGBM 模型，將測試列的 `vt_ordinal` 改寫為該鄰近訓練 VT 的序號（如 `E2_LVT` 測試列由 `1` 改為 `2`、`E2_RVT` 由 `2` 改為 `1`、`E2_SLVT` 由 `0` 改為 `1`、`E2_SRAM` 由 `3` 改為 `2`），檢驗輸出與原測試預測是否**逐位元完全相同（diff == 0.0）**；若全為 0，則從模型結構層面直接證明測試點落入完全相同的葉節點集合。
  2. **決策樹分裂閾值稽核**：由 LightGBM `dump_model()` 抽取所有 `split_feature == vt_ordinal` 的閾值，直接確認所有分裂點皆位於訓練值之間、無法在留出 VT 形成新區間。
  3. **相對照抄誤差比值指標**：除了報 `MAE(pred, y_nb)`，並報 `MAE(pred, y_true) / MAE(y_true, y_nb)`（7 組中皆約 `1.0001–1.0004`）與 `MAE(pred, y_nb) / MAE(y_true, y_nb)`（僅 `1.3%–2.5%`），可更直觀呈現「幾乎 100% 誤差來自照抄」。

---

### [V-F6] PASS
**證據**：
1. 讀取 `experiments/plan_v4/m1/vt_ratio/E2.jsonl` 內 4 折各 24 組 `info.k_vt`（共 96 筆數值），並以 `src/plan_v4_baselines.py::kvt_table` 在桌機快取上獨立重算 `E2_LVT` 折交叉驗證：`match_rate = 1.0`（`4410/4410` 校準列）、與存檔 `info.k_vt` 最大絕對差 **`0.000e+00`**（見 `vf_non5.log` L62）。
2. 逐一核對 96 組數值與 `docs/RESULTS_PLAN_v4_M1_BASELINES_ANALYSIS_2026-12-11.md` 表 4.4（L164–171），四位小數完全吻合：

| Family | Arc | Corner (FF / TT / SS) | `E2_LVT` (ref RVT) | `E2_RVT` (ref LVT) | `E2_SLVT` (ref RVT) | `E2_SRAM` (ref RVT) |
|---|---|---|---:|---:|---:|---:|
| AO | `cell_fall` | FF / TT / SS | 0.8067 / 0.7989 / 0.7657 | 1.2359 / 1.2516 / 1.3059 | 0.6769 / 0.6653 / 0.6372 | 1.2887 / 1.3504 / 1.4231 |
| AO | `cell_rise` | FF / TT / SS | 0.8387 / 0.8020 / 0.7718 | 1.1923 / 1.2469 / 1.2957 | 0.7367 / 0.6809 / 0.6353 | 1.1671 / 1.2107 / 1.2422 |
| INVBUF | `cell_fall` | FF / TT / SS | 0.8410 / 0.8315 / 0.7979 | 1.1890 / 1.2026 / 1.2533 | 0.7291 / 0.7170 / 0.6815 | 1.2384 / 1.3082 / 1.4049 |
| INVBUF | `cell_rise` | FF / TT / SS | 0.8612 / 0.8314 / 0.7962 | 1.1612 / 1.2028 / 1.2559 | 0.7575 / 0.7200 / 0.6720 | 1.1554 / 1.1950 / 1.2314 |
| OA | `cell_fall` | FF / TT / SS | 0.8121 / 0.7893 / 0.7586 | 1.2314 / 1.2670 / 1.3182 | 0.6958 / 0.6604 / 0.6224 | 1.3033 / 1.3783 / 1.4859 |
| OA | `cell_rise` | FF / TT / SS | 0.8371 / 0.8048 / 0.7903 | 1.1946 / 1.2426 / 1.2653 | 0.7270 / 0.6821 / 0.6590 | 1.1609 / 1.1956 / 1.2312 |
| SIMPLE | `cell_fall` | FF / TT / SS | 0.8063 / 0.7861 / 0.7581 | 1.2376 / 1.2722 / 1.3192 | 0.6759 / 0.6547 / 0.6138 | 1.3021 / 1.3794 / 1.4884 |
| SIMPLE | `cell_rise` | FF / TT / SS | 0.8605 / 0.8325 / 0.7998 | 1.1622 / 1.2012 / 1.2503 | 0.7727 / 0.7280 / 0.6800 | 1.1467 / 1.1899 / 1.2227 |

3. 三個維度的最大極差與中位數極差對照（見 `vf_non5.log` L75–122）：

| Fold | 同一 `(corner, rise/fall)` 下 **family 間** 最大差（中位數） | 同一 `(family, rise/fall)` 下 **corner 間** 最大差（中位數） | 同一 `(family, corner)` 下 **rise/fall 間** 最大差（中位數） |
|---|---:|---:|---:|
| `E2_LVT` | 0.045434 (0.032633) @ `TT, fall` | **0.066914** (0.050852) @ `AO, rise` | **0.054199** (0.022588) @ `SIMPLE, FF` |
| `E2_RVT` | 0.069513 (0.047140) @ `TT, fall` | **0.103378** (0.084194) @ `AO, rise` | **0.075448** (0.032317) @ `SIMPLE, FF` |
| `E2_SLVT` | 0.067762 (0.050151) @ `SS, fall` | **0.101351** (0.070713) @ `AO, rise` | **0.096787** (0.029784) @ `SIMPLE, FF` |
| `E2_SRAM` | 0.083476 (0.042787) @ `SS, fall` | **0.186275** (0.105193) @ `SIMPLE, fall` | **0.265722** (0.164417) @ `SIMPLE, SS` |

**說明**：
四折皆呈現「corner 變動與 rise/fall 變動顯著大於 family 間變動」（尤以 `E2_SRAM` 的 rise/fall 極差 `0.2657` 與 corner 極差 `0.1863` 為 family 極差 `0.0835` 的 2.2×–3.2×），支持審查者主張。附註：family 間差異雖較小但非為零（約 `0.045–0.083`），忽略 family 分組的 `vt_ratio_sens_single_inv` 會使內插 MAE 由 `3.4977` 升至 `3.8443 ps`（+9.9%），故論文表述應寫「family 差異相對較小」而非「無差異」。判 **PASS**。

---

### [V-F7] PASS
**證據**：
檢查 `experiments/plan_v4/m1/*/E2.jsonl`、`summary.json`、`scripts/plan_v4_m1.py`（L349–352 `share = (name, validation_vt(manifest, seed))`、L821–839 `summarize`）並逐位元比對 `.npz` 預測檔（見 `vf_non5.log` L125–174）：

| E2 方法 | 每折記錄筆數 | 每折實際相異結果數（`macro_MAE` & `.npz` 逐位元） | Seed 重用關係 | `summary.json` `macro_MAE_sd` (`primary`) | 算式驗證：`std(n=5, ddof=1)` vs `std(n=2, ddof=1)` |
|---|---:|---:|---|---|---|
| `ridge_log_quad` | 5 | **2** | `37,71 → 11`；`53 → 23` | interp `0.1448286608` / extrap `0.0057328469` | `n=5`: `0.1448286608` / `0.0057328469`（完全吻合）；`n=2`: `0.186973` / `0.007401` |
| `ridge_log_linear` | 5 | **2** | `37,71 → 11`；`53 → 23` | interp `0.0100602141` / extrap `0.0258087162` | `n=5`: `0.0100602141` / `0.0258087162`（完全吻合）；`n=2`: `0.012988` / `0.033319` |
| `lgbm` | 5 | **2** | `37,71 → 11`；`53 → 23` | interp `0.0008888626` / extrap `1.9189412854` | `n=5`: `0.0008888626` / `1.9189412854`（完全吻合）；`n=2`: `0.001148` / `2.477343` |
| `vt_ratio` | 1 | **1** | 無 seed (`None`) | `null` (`nan`) | 確定性單一值 |
| `vt_ratio_sens_*`（3 變體） | 1 | **1** | 無 seed (`None`) | `null` (`nan`) | 確定性單一值 |

**說明**：
`ridge_log_quad`、`ridge_log_linear`、`lgbm` 每折均確僅有 **2 個**相異計算結果（其餘 3 個 seed 透過 `memo[share]` 直接複製），而 `summarize` 對 5 個 seed（實為 `[a, b, a, b, a]`）計算 `std(ddof=1)`，其結果恰好等於兩相異值差 `|a - b| × √0.3`（比 `n=2` 樣本標準差 `|a - b| / √2` 低約 `22.5%`）。主張完全屬實（並註記 `bf8247b` 已於 `scripts/plan_v4_m1.py` 新增 `summarize_e2_equal_valvt` 與表頭警語，唯 repo 內 `experiments/plan_v4/m1/summary.{md,json}` 尚未以新腳本重新產出）。判 **PASS**。

---

## 三、計畫文件一致性（`V-D1`–`V-D6`）

> **版本說明**：以下每條皆以清單受審 commit `44a0dd5`（已匯出為 `PLAN_44a0dd5.md`、`TRACKER_44a0dd5.md`）為主要判定基準，並逐一對照至現行 HEAD（`d3cf633`）註明已修正或新產生的差異。

### [V-D1] PASS
**證據**：
1. `EXPERIMENT_PLAN.md` S3（`44a0dd5` L21 與 `HEAD` L71）：引用 M0-03r 收斂組為 `hidden_dims=128-128-64`、`lr=1e-3`、`weight_decay=1e-5`、`epochs=3000`、`patience=150`、`micro_batch=1024`、`zscore`，並引用 M0-03「14/15 run 的 `best_epoch` 為 193–200」。
2. `experiments/plan_v4/m0/M0-03r/summary.md` L6 原文：
   > `- **固定超參數**：hidden_dims=[128, 128, 64]、lr=1e-3、weight_decay=1e-5、epochs=3000、patience=150、micro_batch=1024、select_best=val、device=cuda（GTX 1070）`
3. `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` L352 原文：
   > `> **已被取代（2026-12-04）**：本次 15 個 run 中 14 個 best_epoch 在 193–200（另 1 個在 148 提前停止），訓練未收斂（epochs 200 × micro-batch 8192，每個 epoch 僅 1–4 次參數更新）。`
4. 進一步查核原始表 `experiments/plan_v4/m0/M0-03/summary.md` L17–31：15 個 run 的 `Best / Run Epochs` 分別為 `200/200, 200/200, 199/200, 199/200, 200/200, 200/200, 128/148, 200/200, 200/200, 199/200, 194/200, 199/200, 196/200, 193/200, 196/200`——確有 14/15 個 run 的 `best_epoch` 落在 `193–200`（另 1 個 `XNOR2/zscore` 為 `best_epoch=128, epochs_run=148`）。
5. 至 `HEAD`（`d3cf633`）S3 新增引用「M0-03r 單 run `32.56–128 s`、最大 type 約 74 萬列」，與 `M0-03r/summary.md` L7（`32.56–128.00 s`）及 `PLAN_v4_REVISION` L411（`AO333`/`OA333` 各 `740,880` 列）完全吻合。

**說明**：
`44a0dd5` 與 `HEAD` 引用數字全部與原始檔逐項相符。判 **PASS**。

---

### [V-D2] FAIL
**證據**：
逐條對照 `EXPERIMENT_PLAN.md`（`44a0dd5` L17–31 與 `HEAD` L11–85）與 `docs/PLAN_v4_REVISION_2026-12-11.md`（§B-2 L91–96、§B-3 L98–112、§C-4 L148–156、§D-1 L162–167、§D-2 L169–184、§D-4 L197–216、§H-3 L393–401），查出以下明確矛盾與含糊：

#### A. 在受審基準 `44a0dd5` 即已存在之矛盾／含糊
1. **S1 平均順序 vs `REVISION` §C-4（L154）與 `summarize_e2_equal_valvt`（`plan_v4_m1.py:842-865`）**：
   - S1（L19）規定 E2 平均順序為：**同驗證 VT 的 seeds 平均 → 兩驗證 VT 等權 → 同 regime 的 folds 平均**。
   - `REVISION` §C-4（L154）規定：「E2、E3、ET 的 macro R²（與 macro MAE）先在每折內計算，**再對折、對 seed 平均，與 M1 `summary` 的做法一致**」（即現行 3:2 順序）。
   - 更糟的是，實作的 `summarize_e2_equal_valvt` 只計算 `macro_MAE_eq_valvt`，**未計算等權版 `macro_R2` 與 `macro_P99RE_pct`**，若直接套用會導致 MAE 走 1:1 而 R²/P99RE 走 3:2 的口徑分裂。
2. **S3 vs `REVISION` §D-1 第 2 點（L165–166）與 §D-2（L177）**：
   - S3（L21）將「調參前」改鎖為 `epochs=3000, patience=150, micro_batch=1024`。
   - `REVISION` §D-1 第 2 點正文（L165）仍保留 `micro_batch=8192, patience=20`（僅於 L166 加註待審閱）；且 **`REVISION` §D-2（L177）搜尋空間的 `batch size` 只列 `2048、8192、32768`，未包含 S3 的預設值 `1024`**（意即調參空間不含「調參前預設值」本身！）。
3. **S7 vs `REVISION` §B-2（L96）**：
   - 在 `44a0dd5` 時，S7（L25）將「逐 seed refit vs 各驗證 VT 中位數」列為「**尚未生效／待使用者確認**」；但 `REVISION` §B-2（L96，已於 2026-12-14 定稿）早寫成「**實作定案**：MLP 在 E2 採用與 M1 LightGBM（逐 seed 固定 `best_iteration` 重訓）對齊的兩段式重訓」，兩檔狀態互相牴觸。（註：至 `6663b35` / `HEAD` L75，S7 已改為「已鎖定：維持與 M1 對齊」，與 §B-2 消除矛盾，但驗證清單 `AGY_VERIFY` §六 L110 尚未同步移除。）
4. **S6（L24）內部數字沿用跨 scope 錯誤**：
   - S6 寫「與校準 cell 4→8 顆的收益 `0.25／0.59 ps` 同量級」，此數字承襲 `[V-F1]` 的跨 scope 混比，同 `common_ratio_sensitivity` scope 實為 `0.28／0.64 ps`。
5. **S8（`44a0dd5` L26）內在邏輯矛盾**：
   - 同時寫「選參只用 E2 內層驗證」又寫「H1 若在 E1 選候選，須先確認不含留出 VT 的資訊」——但 E1 定義即含全部 4 個 VT，根本不可能不含留出 VT。（註：至 `6663b35` / `HEAD` L76 已修正為明禁 E1 預篩，並新增 S14。）
6. **S4 / S6 vs `REVISION` §H-3（L397–399）**：
   - §H-3（L397）仍把 `lgbm` 列在 Tier 1 目標（「勝過 `ridge_log_quad` 與 `lgbm`」），且 L399 只提「至少在外插 fold 持平或更好」（無 δ、未含內插）；S6 則改為內插、外插分別判定，且 S5（`HEAD` L73）Tier 1 確認性對手只留 `ridge_log_quad`。

#### B. 至 `HEAD`（`d3cf633`，特別是 `486fa88` 專班範圍區塊）新產生的衝突／含糊
1. **專班範圍（L15）vs S2（L70）**：專班範圍 L15 寫「統計：逐折 macro MAE、P99RE、**5 seeds 的 mean ± SD**，不做假設檢定」；但 S2（L70）明禁把 E2 確定性基準（有效 `n=2`）的 SD 與 MLP 的 5-seed SD 並列，L15 未區分兩者，極易違背 S2。
2. **專班範圍（L15, L17）vs S6（L74）與 S10（L78）**：專班範圍將 `REF-T2`、`REF-T3`、`M1-07 oracle` 全降為「不做／選做」，核心 5 對手中 ANN 只剩 Tier 1 的 L1 MLP；然而已鎖定的 S6（δ=10%）專屬於「Tier 3 主表中 ANN 對 `vt_ratio`」，且 S10 的 E2 三問前兩問（零校準代價 `REF-T2`、同資訊增益 `REF-T3`）都以 `M2-REF` 為主體。若專班不做 `REF-T2/T3`，S6 與 S10 核心敘事將落空。
3. **專班範圍（L19）vs S7（L75）與 S15（L83）**：專班範圍 L19 稱 Ridge+「**CPU 確定性不需 seed**」，但 S15（L83）與 `scripts/plan_v4_m1.py` 實作皆為「`α` 用驗證 VT 選、再以 3 個 VT 重訓（S7，逐 seed）」，每折因 2 個驗證 VT 輪替仍有 2 個相異結果（5 seeds 寫 5 筆），「不需 seed」說法不精確（`RIDGEPLUS_SPEC.md` §6.1 第 5 點亦點出此衝突）。
4. **S15（L83）vs Block 2（L238）與 `RIDGEPLUS_SPEC.md` §3.6**：S15 寫 Ridge+「`all` 另報」，與 Block 2 L238 規定「`Ridge+` 另報 `167 cells × reference 有對應的列`（即 `matched_all`）」及程式 `audit_records`（`plan_v4_m1.py:922` 明禁 Ridge+ 報 `all`）直接牴觸。
5. **專班範圍（L17）vs 同檔 L65 / L85「尚待決定」**：L17 已把 Block 3–5 寫入「不做／選做」，但 L65 與 L85 仍留著「Block 3–5 與 C2 在新範圍下的去留尚未決定」。

**說明**：
無論以 `44a0dd5` 或 `d3cf633` 核對，皆存在多處實質矛盾與含糊，非「沒有矛盾」。建議統一補齊等權表指標、將 `1024` 納入 §D-2（或另訂專班 `M2-10` 候選清單）、修正 S15 `all → matched_all` 與專班範圍 L15/L19/L85 的文字對齊，並明確界定「專班不做 `REF-T2/T3` 時 S6 與 S10 應如何對應」。判 **FAIL**。

---

### [V-D3] PASS
**證據**：
實際執行 `"C:\Program Files\Git\cmd\git.exe" -C C:\Users\User\claude_project\nldm-ann show 44a0dd5 -- docs/PLAN_v4_REVISION_2026-12-11.md`：
```diff
diff --git a/docs/PLAN_v4_REVISION_2026-12-11.md b/docs/PLAN_v4_REVISION_2026-12-11.md
index cdfc69c..ced5ea7 100644
--- a/docs/PLAN_v4_REVISION_2026-12-11.md
+++ b/docs/PLAN_v4_REVISION_2026-12-11.md
@@ -163,6 +163,7 @@
 
 1. 只看 validation 選超參數；test 每個最終設定只評一次。
 2. 「調參前」的設定就是現在的預設值（`hidden_dims=128-128-64`、`lr=1e-3`、`weight_decay=1e-5`、`micro_batch=8192`、`patience=20`、`zscore`），在看任何結果前鎖定。
+   > **2026-12-17 擬修訂（待使用者審閱）**：`micro_batch=8192`、`patience=20` 搭配 200 epochs 在 M0-03 判定未收斂（14/15 run 的 `best_epoch` 為 193–200），而 zscore 是在 `epochs=3000`、`patience=150`、`micro_batch=1024`（M0-03r）下選出。建議「調參前」改鎖 M0-03r 整組，並以 `stage1_hit_epoch_cap` 判定收斂，見 `EXPERIMENT_PLAN.md` S3。審閱確認前本條維持原文。
 3. 調參只在代表性 type 子集上做，選出的設定套用到全部 86 個 type。子集在調參前鎖定並寫入檔案。
```
另查 `git log --oneline 44a0dd5..HEAD -- docs/PLAN_v4_REVISION_2026-12-11.md`：
- `c4c7846` **並未改動** `PLAN_v4_REVISION_2026-12-11.md`。
- 後續僅有 **`6663b35`** 改動過此檔，在 §D-4 標題下方（第 199 行）再新增 1 段擬修訂引言（`> **2026-12-17 擬修訂（待使用者審閱）**：H1（在 E1 搜尋）的候選已間接看過 E2 留出 VT 的資料，擬改為 E2 內層直接搜 15–20 組、取代 H1＋H2，時間估 5–13 hr，見 EXPERIMENT_PLAN.md S14。審閱確認前本節維持原文。`），原文同樣隻字未動。

**說明**：
`44a0dd5` 的 diff 嚴格只有 §D-1 第 2 點下方新增的一段引言，原文零改動；至 `d3cf633` 亦僅多出 `6663b35` 在 §D-4 下方加的一段引言。判 **PASS**。

---

### [V-D4] PASS
**證據**：
1. 比對 `EXPERIMENT_TRACKER.md`（`44a0dd5` L18–21 與 `HEAD` L18–21，兩版 M1-01–M1-04 內容完全相同）與 `experiments/plan_v4/m1/summary.md`：
   - **M1-01**：E1 `lut_linear` = `1.9758 ps`（`summary.md` L21 = `1.9758`）；`lut_linear` / `lut_linear_logaxes` 各 5/5 runs、4467 s（吻合 `HANDOFF.md` L20）。
   - **M1-02**：E1 `ridge_log_quad` = `9.6561`（L37）；E2 `primary` 內插／外插 = `8.4929／13.6442`（L44, L43）；`ridge_log_{quad,linear}` 各 E1=5／E2=20／E3=380 runs（合計 810 runs，吻合 `HANDOFF.md` L22）。
   - **M1-03**：E1 `lgbm` = `1.2116`（L9）；E2 `primary` 內插／外插 = `19.2347／21.0183`（L16, L15）；E1=5／E2=20／E3=380 runs（合計 405 runs）。
   - **M1-04**：E2 `vt_ratio` `primary` 內插／外插 = `3.4725／5.8365 ps`（L56, L55）；`size_ratio` 76 folds 對應率 1.0（合計 `4 + 3×4 + 76 = 92` runs；M1 總計 `10 + 810 + 405 + 92 = 1,317` runs，與 `summary.md` L64 完全一致）。
2. `lgbm` 約 14 hr 加總驗算（核對 `HANDOFF.md` L23–25 與實測 log `experiments/plan_v4/m1/logs/S5_lgbm_*.log`）：
   - `M1-S5a`（E3）：`13,137 s`（`S5_lgbm_E3.log`: `[done] lgbm 13137s`）
   - `M1-S5b`（E1）：前 4 seeds `18,354 s` + 續跑 seed 71 `4,636 s`（`S5_lgbm_E1_resume.log`: `[done] lgbm 4636s`）
   - `M1-S5c`（E2）：`15,420 s`（`S5_lgbm_E2.log`: `[done] lgbm 15420s`）
   - 總和：`13137 + 18354 + 4636 + 15420 = 51,547 s = 14.3186 hr`（約 14 hr，完全吻合）。

**說明**：
全部數字、run 數與 14 hr 來源皆逐項吻合。小註記：M1-04 的 `Split` 欄仍沿用舊字樣 `5 seeds`（實為確定性 `seeds=1`），建議後續順手改為「確定性（不需 seed）」。判 **PASS**。

---

### [V-D5] PASS
**證據**：
讀取 `src/plan_v4_splits.py`（L15 `VT_ORDER = ("SLVT", "LVT", "RVT", "SRAM")`、L17 `SEEDS = (11, 23, 37, 53, 71)`、L64–73 `e2_manifests`、L171–176 `validation_vt`、L187–200 `resolve_split`）、`src/plan_v4_train.py`（L195–201 `fit_feature_normalization`、L406, L444, L525–527）以及 `experiments/plan_v4/manifests/E2_LVT.json` 與 `E2_RVT.json`，嚴密推導如下：

#### 情況一：`E2_LVT`（`heldout_vt = LVT`, `reference_vt = RVT`）
- `train_vts = [v for v in VT_ORDER if v not in ("LVT", "RVT")] = ["SLVT", "SRAM"]`。
- 依 `validation_vt(manifest, seed) = train_vts[SEEDS.index(seed) % 2]`：

| Seeds | `SEEDS.index % 2` | `val_vt` | Stage 1 原始訓練 VT（2 個） | **剔除 `ref=RVT` 後 Stage 1 訓練 VT** | Stage 2 refit 原始 VT（3 個） | **剔除 `ref=RVT` 後 Stage 2 訓練 VT** |
|---|---:|---|---|---|---|---|
| `11, 37, 71` | 0 | `SLVT` | `{RVT, SRAM}` | **`{SRAM}`（僅 1 個 VT；`vt_ordinal ≡ 3`）** | `{SLVT, RVT, SRAM}` | `{SLVT, SRAM}`（2 個 VT） |
| `23, 53` | 1 | `SRAM` | `{SLVT, RVT}` | **`{SLVT}`（僅 1 個 VT；`vt_ordinal ≡ 0`）** | `{SLVT, RVT, SRAM}` | `{SLVT, SRAM}`（2 個 VT） |

#### 情況二：`E2_RVT`（`heldout_vt = RVT`, `reference_vt = LVT`）
- `train_vts = [v for v in VT_ORDER if v not in ("RVT", "LVT")] = ["SLVT", "SRAM"]`。

| Seeds | `SEEDS.index % 2` | `val_vt` | Stage 1 原始訓練 VT（2 個） | **剔除 `ref=LVT` 後 Stage 1 訓練 VT** | Stage 2 refit 原始 VT（3 個） | **剔除 `ref=LVT` 後 Stage 2 訓練 VT** |
|---|---:|---|---|---|---|---|
| `11, 37, 71` | 0 | `SLVT` | `{LVT, SRAM}` | **`{SRAM}`（僅 1 個 VT；`vt_ordinal ≡ 3`）** | `{SLVT, LVT, SRAM}` | `{SLVT, SRAM}`（2 個 VT） |
| `23, 53` | 1 | `SRAM` | `{SLVT, LVT}` | **`{SLVT}`（僅 1 個 VT；`vt_ordinal ≡ 0`）** | `{SLVT, LVT, SRAM}` | `{SLVT, SRAM}`（2 個 VT） |

（`E2_SLVT` 與 `E2_SRAM` 同理，4 折 × 5 seeds 無一例外：剔除 reference VT 後，Stage 1 恰剩 **1 個 VT**，Stage 2 恰剩 **2 個 VT**。）

**說明**：
審查者對 `M2-REF-T2` 的雙面設計風險論斷完全成立：
1. **若保留 reference VT 自己的列**：在該列上 `y_ref == y`，直接預測 `y` 時等於把標準答案當輸入（退化為恆等映射），預測殘差時 `r ≡ 0` 且在 Stage 1 佔訓練列約 50%、Stage 2 佔約 33%。
2. **若剔除 reference VT 自己的列**：Stage 1 僅剩 **1 個訓練 VT**，其 `vt_ordinal` 為常數（標準差 = 0），經 `fit_feature_normalization`（`src/plan_v4_train.py:200`：`std = np.where(std < 1e-12, 1.0, std)`）正規化後**全為 `0.0`**，模型在 Stage 1 完全學不到任何跨 VT 趨勢，甚至在 `E2_LVT`/`E2_RVT` 的 `s11/37/71`（只剩 `SRAM`，殘差恆正）驗證 `SLVT`（殘差恆負）時，預測方向完全相反，使早停 `best_epoch` 徹底失效。判 **PASS**。

---

### [V-D6] FAIL
**證據**：
逐列核對 `EXPERIMENT_TRACKER.md` 於 `44a0dd5`（`TRACKER_44a0dd5.md`）與 `HEAD`（`d3cf633`）兩版本之依賴圖與狀態／備註欄位：

#### A. 受審基準 `44a0dd5` 之檢核（無循環依賴，但有 4 項前置／阻塞缺陷）
1. **漏列 `M2-00` 前置**：`M2-00`（L25）Notes 自己寫明「M2-05 前必須完成，否則 MLP 與 M1 不能同口徑比較」，但 `M2-01`（L26）、`M2-02`（L27）僅寫 `BLOCKED (M0-03, M1)`、`M2-05`（L30）僅寫 `BLOCKED (M2-02)`，皆漏掉 `M2-00`。
2. **過時阻塞 `M0-03, M1` 與 `M2-02`**：`M0-03` 與 `M1-01..04` 均已 `DONE`，`M2-01`/`M2-02` 寫 `BLOCKED (M0-03, M1)` 形同被未決的 `M1-05` 卡住（違反 `REVISION` §E-1「不阻擋 M2 Tier 1」）；且 `M2-05` 被 `M2-02` 卡住（違反 `REVISION` §H-2 先做 E1＋E2 預設 L1 MLP）。
3. **不必要阻塞 `M2-REF-T3 BLOCKED (M2-REF-T2)`（L36）**：`REF-T3`（Tier 3，4 顆校準 cell）並不依賴 `REF-T2`（Tier 2，零校準），反漏列 `M2-00` 與 `M1-07`。
4. **漏列 `S3` 預設設定確認與 `H0` 計時試跑前置**：M2 開跑前須先確認收斂預設設定，未出現在 `M2-02`/`M2-05` 阻塞欄。

#### B. 至 `HEAD`（`d3cf633`）之檢核（仍無循環依賴，上述 4 項已大多修復，但新產生／殘留 5 處過時與漏列）
1. **`M1-05`（L22）Notes 過時**：Notes 仍寫「**尚無腳本**」「實作前須對照 PDF 確認殘差是否在 log 域與特徵細節」，但 `d3cf633` 已實作 `scripts/plan_v4_m1.py ridgeplus` 子命令與 10+ 項測試（含 `--val-only` / `--open-test` 閘門），且 `ad424a2` 已完成使用者人工核對 Fig. 2 與 Table 5。
2. **`M1-06`（L23）同一列 Status 與 Notes 自相矛盾**：Status 寫「`READY（腳本與測試完成 2026-12-17；待桌機以真實快取執行 plan_v4_m1.py refcopy）`」，但同一列 Notes 結尾仍留著「**尚未有腳本**」。
3. **漏列 `H0` 計時試跑列與前置**：`EXPERIMENT_PLAN.md` 專班時程（L23）與 S3（L71）都規定先完成「H0 計時試跑（含最大 type 與兩段式 refit）」，但 Tracker 完全沒有 `H0` 項目，且 `M2-02`（L27）、`M2-05`（L30）、`M2-10`（L35）皆未列 `H0` 為前置。
4. **依賴關係與專班 `OPTIONAL` 優先級錯位**：`M2-REF-T2`（L38）與 `M2-REF-T3`（L39）皆標 `BLOCKED (..., M1-07)`，但 `M1-07`（L24）已降為 `OPTIONAL`；且 `M2-REF-T2` 未把「S13 判準門檻定案」列進 `BLOCKED` 括號中。
5. **殘留舊備註**：`M2-02`（L27）Notes 仍寫「執行 L0→L1 gate（CI 上界 ≤ 1.10）」，但 `M2-01`（L0）已降 `OPTIONAL` 且 `M2-02` 未依賴 `M2-01`；`M0-02`（L15）Notes 仍寫「待桌機 `plan_v4_w2.py --only-l0` 產生並 commit」（實已於 2026-12-05 S12 完成，`HANDOFF.md` L50）。

**說明**：
無循環依賴，但在 `44a0dd5`（4 處核心前置錯誤）與 `d3cf633`（`M1-05`/`M1-06` 腳本狀態過時矛盾、缺 `H0` 前置、殘留 L0 gate 與舊文字）皆不滿足「前置與阻塞關係合理」。判 **FAIL**。

---

## 五、補充意見（4 項）

### 1. 對 S1–S11，哪些不建議採納？理由
1. **不建議採納 S5 完整版（163-cell paired bootstrap + Holm 6 重校正）作為主線必做**：
   - `486fa88` 已將其降為選做是正確判斷。理由：(a) E2 僅 4 折、SRAM 屬結構不同元件，Fable 自己也指出 163 顆 cell 之間因同 type 多 size 而高度相關，cell-level bootstrap CI 極窄，反易被誤讀成「跨 VT 統計顯著」；(b) 專班 4–5 個月時程內不需要做複雜的 Holm 多重檢定框架，改報「四折逐折點估計 + 163 顆 cell 勝率（win rate）與差值中位數／IQR + 86-type 等權穩健性附表」已足夠誠實且透明。
2. **不建議採納 S3 將 `micro_batch=1024, epochs=3000, patience=150` 一刀切套用於全 86 types（未經 H0 校正前）**：
   - `M0-03r` 的 5 個 types 訓練列僅數千至 2.6 萬列（每 epoch 6–25 步），而全庫最大 type `AO333`/`OA333` 在 E2 refit 階段達 **~55.6 萬列**（`micro_batch=1024` 每 epoch 高達 **543 步**！），兩者每 epoch 更新次數相差 **20–90 倍**。一刀切套用小 type 預算極可能使超大 types 耗時暴增、優化動態失衡。建議先跑完 H0（涵蓋 `AO333`/`OA333` 與兩段式 refit）後，再決定是否按資料量分級 batch size 或固定總更新步數下限。
3. **不建議採納 S9(b) 的第三個 oracle（每個格點序號一個 `k`）作為「必跑」**：
   - 前兩個 oracle（每組一個 `k`、每張表一個 `k`）已足以切分出「常數倍率地板」與「跨 cell/arc 變異上限」；跨不同 size 時同格點序號對應的絕對 `(slew, load)` 不同，第三個 oracle 的實務判讀價值有限，不宜拿來阻塞 `M2-REF`。
4. **不建議採納 `44a0dd5` 原版 S8 的含糊文字**（「H1 若在 E1 選候選，須先確認不含留出 VT 資訊」）：邏輯上不可能成立（E1 必含全 4 VT），應採 `6663b35` 修正版（明禁 E1 預篩）。
5. **S1 建議補強而非半套採納**：現行 `summarize_e2_equal_valvt` 只輸出 `macro_MAE_eq_valvt`，未輸出等權版 `macro_R2` 與 `macro_P99RE_pct`，會造成 MAE（1:1）與 R²/P99RE（3:2）口徑分裂；若採納 S1，應一次把三個主要指標都納入等權表。

### 2. 審查報告中哪些建議過度，或與已完成工作／專班範圍衝突？
1. **與 2026-12-14 已完成修正及實測紀錄（`2a356f3`、`PLAN_v4_REVISION_VERIFY_RESULT_agy_2026-12-14.md`）脫節／重複**：
   - `FABLE_REVIEW_E2_DESIGN` §2-4（L147, L153）稱 `REV §B-2` 仍寫沒有重訓、並稱桌機冒煙測試查不到紀錄——實則 `2a356f3` 已更新 `REV §B-2`（L96）為逐 seed 兩段式重訓，且 `V-T10`（L425–440）已留存完整 GTX 1070 冒煙實測紀錄（`7.87 s`、`41.43 MiB`、`best_epoch=refit=19`、`test.macro.MAE=21.4586 ps`）。
   - `FABLE_REVIEW_THESIS_STATS_LIT` §1.3 第 7 點（L57）稱 `V-B11` 無結案紀錄、`FABLE_REVIEW_CODE_METRICS` §1（L48）稱 `V-B3` 未確認——兩項皆已於 2026-12-14 驗證報告 `V-B11`（L154–162）與 `V-B3`（L114–116）在桌機實測結案（且本次 `V-F5` 已補完 4 折全量）。
2. **超出專班範圍（`486fa88`）的過度建議**：
   - **`FABLE_REVIEW_E2_DESIGN` §6 的 10 項新消融（6-1–6-10）與 §5-3 五點校準成本曲線（0/1/4/8/12 顆）**：包含額外目標參數化（6-4）、Tier 3 線性殘差對照（6-5）、三組 VT 編碼（6-6）、refit 前後雙評（6-7）、SLVT 改換 LVT reference（6-8）等，工作量遠超專班 4–5 個月在職每週 15–20 小時上限，屬於期刊擴充等級而非專班主線。
   - **`FABLE_REVIEW_THESIS_STATS_LIT` §3.2–3.5 的多套重抽／檢定疊加 + §4 重寫 20+ 份舊文件**：同時做 percentile bootstrap、BCa bootstrap、86-type cluster bootstrap、family 分層 bootstrap、Holm 校正與 Wilcoxon 檢定，在專班不做假設檢定（`486fa88` L15）的定位下過度設計；舊文件也只須維護現行核心 5 份文件，其餘歷史報告標註封存即可。
   - **`S14` 960–1,280 次完整巢狀 HPO 與 `FABLE_REVIEW_CODE_METRICS` §7.2 完整 Optuna＋sqlite＋pruning＋全套 CLI 改寫**：專班範圍已精簡為 `M2-10` 5–8 組固定候選，直接用確定性清單巡檢比導入 Optuna（且在 GPU 上 TPE 路徑不可重現）更簡潔可靠。

### 3. 計畫中最危險的 3 個假設
1. **假設一：「在專班範圍把 `REF-T2` 與 `REF-T3` 都降為選做後，僅靠 Tier 1 L1 MLP 就能撐起主表與論文故事，不被 `vt_ratio`（3.47／5.84 ps）壓垮」**
   - `vt_ratio` 只靠 4 顆校準 cell × 24 個常數就達 `3.47／5.84 ps`，Tier 1 最強基準 `ridge_log_quad` 為 `8.49／13.64 ps`（差距 > 2.3×）。專班核心 5 個對手中，Tier 2 放了 `Ridge+` 與 `k=1`、Tier 3 放了 `vt_ratio`，唯獨 **ANN 只存在於無 reference 的 Tier 1**！這不僅讓 Tier 1 L1 MLP 幾乎必然大幅輸給 `vt_ratio`（甚至可能輸給 Tier 2 `Ridge+`），還讓已鎖定的 S6（δ=10%）與 S10（三問）完全沒有對應的 ANN 實驗。若時間允許，最起碼應評估極低成本的 Tier 2/3 reference MLP（或早於第 1 個月底與老師確認「若只有 Tier 1 MLP 輸給 `vt_ratio` 與 `Ridge+`，論文定位能否接受」）。
2. **假設二：「E2 只有 4 折、確定性基準有效 `n=2`，卻仍用『5-seed mean ± SD』與『內插／外插兩折平均』呈現主結論」**
   - 本次 `[V-F2]`、`[V-F5]`、`[V-F7]` 共同揭露三重結構陷阱：(a) `ridge_log_quad` 外插 SLVT（`8.19 ps`）優於內插 RVT（`9.41 ps`），外插均值 `13.64 ps` 完全由物理結構不同的 SRAM（無 LDD、`k_vt` rise/fall 差達 `0.266`）單折驅動；(b) 確定性基準（Ridge、LGBM、Ridge+）每折僅 2 個相異結果，現行 `summary.md` 採 3:2 偏權且 `n=5` 算出的 SD 低估兩點差 22.5%，若與 MLP 的 5-seed SD（混入權重初始化與驗證 VT 切換）並列即構成統計口徑錯亂；(c) 如 `E2_SRAM s23` 所示，單一內層驗證 VT（`LVT`）就可能觸發早停劇烈分歧（讓 LGBM 退化 7 ps），在有效 `n=2` 下單一內層切分雜訊極大。
3. **假設三：「MLP 與 M1 基準能直接同口徑比較，且 `M0-03r` 的 3000／150／1024 預算可直接套用於全 86 types 的 E2 兩段式重訓」**
   - 截至 `d3cf633`，**`M2-00` 彙總器與共用 Cache 批次執行腳本皆尚未實作**；單獨跑 `src/plan_v4_train.py` 只輸出單 type `all` scope（與 M1 `primary` 差 3–4%，見 `[V-F3]`），逐 type 呼叫 CLI 還會白費 ~14 小時 I/O。此外，M1 全部以 **validation macro MAE** 選參，而 MLP 早停看 **zscore 空間的 micro MSE**（`plan_v4_train.py:297`），兩者對大延遲 cell 與小延遲 cell 的權重不同；再加上大 type（74 萬列）套用 `micro_batch=1024` 且兩段式 refit 更新步數增為 1.5 倍，未經 H0 含大 type 實測前，時間與收斂行為均具高度不確定性。

### 4. 現有測試（截至 `d3cf633`）還缺什麼？
檢視截至 `d3cf633` 的全部 `tests/test_plan_v4_*.py`（`train`、`m1`、`metrics`、`w1`、`w2`），以下 6 類關鍵測試仍缺漏：
1. **MLP E2 特徵面防洩漏下毒測試**：`test_plan_v4_train.py` 僅在 `select_columns` 層檢查欄位名單，尚未實作「在快取特徵矩陣竄改留出 VT 的 `pin_cap_own`、`related_pin_cap_missing` 與 `pvt` 欄後，驗證 E2 訓練權重與 `test_pred.npz` 逐位元不變」的端對端下毒測試。
2. **`src/plan_v4_train.py` 邊界與防呆測試（對應程式現存缺口）**：
   - `not no_test and len(test_idx) == 0`（例如打錯 `--types` 名稱）目前會靜默寫出 `test: null` 且照跑 refit，無報錯也無測試。
   - E2 傳入非 `SEEDS`（如 `--seed 99`）、E1 傳入已刪減的 `r20` manifest、以及 E3 未傳 `--types` 時未自動限定為 `manifest["topology_type"]` 等邊界皆無測試。
   - `--max-train-rows`、`--select-best last`、`signed_log`／`shifted_log` 端對端訓練路徑完全無整合測試。
   - **零 GPU/CUDA 自動化測試**：`test_plan_v4_train.py` 全跑 CPU，缺 `@pytest.mark.skipif(not torch.cuda.is_available())` 的小型 CUDA smoke 測試（驗證 `cuda_device_name`、VRAM 紀錄與 `test_pred.npz` 寫出）。
3. **`src/plan_v4_metrics.py` 的 `NaN R²` 與 `R² < 0` 測試**：`tests/test_plan_v4_metrics.py` 未測試常數 `y_true`（`SS_tot == 0` → `R² = NaN`）在 `micro_macro_metrics_v4` 的 `skipna` 行為，亦無（已知未實作之）`n_groups_R2_nan` / `n_groups_R2_negative` 計數欄測試。
4. **`summarize` 非等長列數加權與等權表完整指標測試**：`test_e2_summary_is_3_to_2_weighted_and_equal_weight_table_matches_hand_calc` 將所有列 `n` 皆設為 `100`，測不到 `E2_RVT` 多 1,372 列時 `micro_MAE` 是否正確依 `n` 加權合併；另未測 `summarize_e2_equal_valvt` 在僅缺 1 個驗證 VT 或多指標擴充時的行為。
5. **`d3cf633` 新增 `ridgeplus` 的剩餘邊界測試**：未測 `ridgeplus --exp E1` / `--exp E3` 應被拒絕（`plan_v4_m1.py:706`）；未測中斷後斷點續跑跳過已完成 run；未測 `--variant A B C` 合併跑與分開跑的逐位元一致；未測某 type 全部無 reference 時觸發 `SystemExit`（L641）。
6. **尚未實作模組的必補契約測試（M2 開跑前）**：`M2-00` 彙總器測試（86 個 type 的 `test_pred.npz` 合併後無重疊、聯集 == `Scopes.test_rows`、缺 1 個 type 即報錯、`primary` 163 cells 與 `vt_ratio` 逐折列數相等、與 `Recorder`/`summarize` 口徑一致）；以及未來若新增 `load_context`、`validation_vt_override`、`refit_epochs` 覆寫、M1-07 oracle 與 bootstrap 腳本之對應單測。


---

# 附錄 C：第四節文獻與書目逐項查證（Worker 4：`V-L1..V-L6, B1..B19`）

# Worker 4 驗證報告：第四節 文獻與書目（`V-L1`–`V-L6`，含 `V-L5 / B1`–`B19` 逐項展開）

- **驗證日期**：2026-12-17
- **審查對象**：`C:\Users\User\claude_project\nldm-ann`（唯讀，未修改、新增或刪除 repo 內任何檔案）
- **對照基準文件**：
  - `docs/review/AGY_VERIFY_FABLE_REVIEW_2026-12-17.md`（第四節 L87–99）
  - `docs/review/FABLE_REVIEW_THESIS_STATS_LIT_2026-12-16.md`（§2.1 L76–101、§2.5 L142–165）
- **外部查證來源**：實際使用 `search_web` 及公開官方書目 API（Crossref REST API `api.crossref.org`、OpenAlex API `api.openalex.org`、arXiv API `export.arxiv.org`、Semantic Scholar API `api.semanticscholar.org`），所有查詢輸出保留於 `F:\nldm-ann-work\verify_2026-12-17\bib_api_results*.json`。
- **桌機本機環境盤點（關鍵前置事實）**：
  - `C:\Users\User\claude_project\nldm-ann\docs\literature\` 下**僅有** `READING_PLAN_2026-12-05.md`，無 `pdf/` 資料夾（`.gitignore` 排除，僅存筆電）。
  - `C:\Users\User\claude_project\nldm-ann\papers\` 下**僅有** `README.md`，無 `LIBMixer_2025.pdf` 等 PDF。
  - `C:\Users\User\claude_project\nldm-ann\reports\` **不存在**（`Test-Path` 回傳 `False`），桌機無 `reports/NLDM 機器學習時序文獻.md`（LITREP）、無 `DOWNLOAD_LOG.md`、無 `digest_thesis.md`。

---

## 總覽統計（共 24 項獨立條目：`V-L1`–`V-L4`、`V-L5 / B1`–`B19`、`V-L6`）

| 判定 | 數量 | 條目編號 |
|---|---:|---|
| **PASS** | 8 | `V-L5 / B1`、`B2`、`B10`、`B11`、`B12`、`B15`、`B16`、`B18` |
| **FAIL** | 3 | `V-L4`、`V-L5 / B8`、`V-L5 / B9` |
| **待確認** | 13 | `V-L1`、`V-L2`、`V-L3`、`V-L5 / B3`、`B4`、`B5`、`B6`、`B7`、`B13`、`B14`、`B17`、`B19`、`V-L6` |

### 本輪最關鍵的 5 項實查糾正與發現

1. **`[V-L4]`（FAIL — 驗證清單本身寫錯期刊名！）**：`AGY_VERIFY_FABLE_REVIEW_2026-12-17.md` L96 括號內將 DL-NLDM（DOI `10.1016/j.asej.2022.101828`）期刊誤寫為 *Alexandria Engineering Journal*；Crossref 與 OpenAlex 官方紀錄證實真正期刊為 ***Ain Shams Engineering Journal***（Vol. 14, Issue 1, Feb 2023, 101828，作者 Waseem Raslan, Yehea Ismail；DOI 前綴 `j.asej` 即 Ain Shams Eng. J.）。Fable 報告 B1 寫對了，是驗證清單 V-L4 寫錯。
2. **`[V-L5 / B8]`（FAIL — Fable 誤稱 `DL-WFDM` 與 `100×` 沒有出處）**：官方摘要直接反證 Fable B8 的說法：`DL-WFDM` 出自本專案 `README.md` L236 已列之 **Raslan & Ismail (2023)**（OpenAlex 摘要：`a novel DL waveform-delay model, DL-WFDM, models cell delays using encoded waveforms`），`100× vs SPICE` 出自 `README.md` L239 已列之 **Ma et al. (`arXiv:2312.12784`)**（arXiv 摘要：`MAPE <= 0.95% and a speed-up of 100X compared with SPICE simulations`）。真正無對應 GNN 來源且疑為誤植的是 **`誤差降 67–80%`**。
3. **`[V-L5 / B9]`（FAIL — Fable 誤讀 `1.4%` 為「最大值不是平均」）**：OpenAlex 官方摘要原文（`10.1016/j.asej.2022.101828`）為 `outperformed 7×7 NLDM-LUT in average percentage errors with up to 1.4% error compared to SPICE and outperformed the non-standard 100×100 NLDM-LUT in maximum percentage errors`。因此 `1.4%` 是**「平均百分比誤差（average percentage errors）最高達 1.4%」**，並非 Fable B9 轉述 LITREP L11 所稱「是最大值不是平均」。
4. **`[V-L5 / B10]`（PASS 附細節更正 — Ma et al. 三版題名與作者差異）**：專案確實混用三版，但題名不同的是 ***Integration* 2025 版**（*Graph neural network based cell library characterization method for fast design technology co-optimization*，5 位作者），而非 Fable 所寫的「ASP-DAC 2024（題目不同）」（ASP-DAC 2024 與 `arXiv:2312.12784` 題名完全相同；三版作者人數分別為 ASP-DAC 4 人、`arXiv:2312.12784` v2 6 人、*Integration* 5 人）。
5. **`[V-L5 / B11]`（PASS 附新發現 — Bai et al. 確認為同篇但作者數 3 人 vs 7 人）**：`arXiv:2505.10799` 官方 metadata 直接綁定 `doi = 10.1109/MLCAD62225.2024.10740261` 且題名、摘要與 MLCAD 2024 逐字幾乎相同，確認為同一篇論文；但 IEEE/ACM Crossref 登錄僅 3 位作者（Tao Bai, Zeyuan Deng, Peng Cao），而 arXiv 版列 7 位作者（多出 Junzhuo Zhou, Ting-Jung Lin, Wei Xing, Lei He），引用前務必核對 PDF 作者頁。

---

## 逐條驗證結果

### `[V-L1]` 待確認
- **證據**：
  1. **桌機本機檢查**：`C:\Users\User\claude_project\nldm-ann\docs\literature\` 下僅有 `READING_PLAN_2026-12-05.md`（無 `pdf/reading_list/04_2025_Tang_KnowledgeTransferLibChar.pdf`）；`docs/literature/READING_PLAN_2026-12-05.md:13,20` 註明該 PDF 位於筆電並被 `.gitignore` 排除。
  2. **Crossref API**（`https://api.crossref.org/works/10.1016/j.mejo.2024.106542`）：確認論文書目為 `Zhengguang Tang, Cong Li, Guangxin Guo, Mingyu Ma, Hailong You, Xiaoling Lin`, *"Knowledge transferring framework for cell library characterization"*, *Microelectronics Journal*, Vol. 156, 106542, Feb 2025（online Dec 2024），Crossref 未收錄摘要與內文。
  3. **Semantic Scholar API**（`DOI:10.1016/j.mejo.2024.106542`）：回傳 `openAccessPdf.status: "CLOSED"`, `abstract: null`（屬 Elsevier 付費牆文章）。
  4. **`search_web` 查證**：公開網頁僅檢得該文研究主題（transfer learning / knowledge transferring framework for standard cell library characterization）與 45 nm / 14 nm 的 80% / 67% 指標概覽，未見 §3.3.2 與 Algorithm 1 原文或逐節技術細節。
- **說明**：已透過外部官方 API 確認 Tang 2025 的書目真實性，但因桌機無 `.gitignore` 排除之本機 PDF（`docs/literature/pdf/reading_list/04_2025_Tang_KnowledgeTransferLibChar.pdf`）且該文為 Elsevier `CLOSED` 付費牆全文，無法親自核對 §3.3.2 與 Algorithm 1 以確認遷移軸（timing arc / PRED）及是否完全不含跨 VT 或 leave-one-VT-out 設定。須在存有該 PDF 的筆電端（或具機構訂閱權限處）開原文檢視 §3.3.2 與 Algorithm 1 後才能結案。

---

### `[V-L2]` 待確認
- **證據**：
  1. **桌機本機檢查**：同 `[V-L1]`，桌機無 `docs/literature/pdf/reading_list/04_2025_Tang_KnowledgeTransferLibChar.pdf`。
  2. **外部 API 與 `search_web` 查證**：Semantic Scholar 確認該文為 `CLOSED`，Crossref / OpenAlex 均無全文或詳細摘要；以 `"Knowledge transferring framework for cell library characterization"` 搭配 `"Wasserstein" / "PRED" / "unseen" / "70%" / "RMSE"` 檢索，均無法取得 §3.1 Table 1、§4.1 切分比例（每個 timing arc 隨機 70/30）或 §4.2.3 unseen corner（固定 SS、內插 V/T）之原文頁碼與表格。
- **說明**：缺筆電端本機 PDF 原文，無法核對 §3.1 Table 1、§4.1 切分方式與 §4.2.3 unseen corner 設定。請於筆電端直接檢視該 PDF 之 §3.1 Table 1、§4.1 與 §4.2.3 原文確認。

---

### `[V-L3]` 待確認
- **證據**：
  1. **本機 `README.md:42-47` 原文**：
     ```markdown
     | 方法 | 對比 SPICE 誤差 | 加速比 |
     |---|---|---|
     | 傳統 7×7 NLDM LUT | 較高 | 基準 |
     | **DL-NLDM**（MLP） | ~1.4% | 顯著提升 |
     | **DL-WFDM**（波形編碼 + ANN） | 更低 | 最佳 |
     | **GNN-based**（含 cell 拓樸） | 誤差降 67–80% | **100× vs SPICE** |
     ```
     且 `README.md:239-240` 列出 GNN 論文：`- "Fast Cell Library Characterization via GNN", arXiv 2312.12784`（`<https://arxiv.org/html/2312.12784v2>`）。
  2. **外部實查 Ma et al.（`arXiv:2312.12784`）官方 arXiv API 摘要原文**：
     `Validation with 512 unseen technology corners and over one million test data points shows accurate predictions of delay, power, and input pin capacitance for 33 types of cells, with a mean absolute percentage error (MAPE) <= 0.95% and a speed-up of 100X compared with SPICE simulations.`
     由此證實 `README.md:47` 的 **`100× vs SPICE`** 確實來自 Ma et al. (`arXiv:2312.12784`)，但該 GNN 論文寫的是 `MAPE <= 0.95%`，**找不到任何「誤差降 67–80%」的 GNN 出處**。
  3. **外部實查 Tang 2025（`10.1016/j.mejo.2024.106542`）**：`search_web` 結果確認 Tang 2025 在 45 nm 與 14 nm 確實報告了 **80%** 與 **67%**（來源摘錄顯示「eliminating the need for expensive SPICE simulations by up to 80% on 45 nm and 67% on 14 nm」／「reductions of 80% on 45 nm and 67% on 14 nm」），但因 Elsevier 付費牆與桌機缺 PDF，無法看到 ScienceDirect / PDF 摘要逐字原文，故無法確認 Tang 2025 摘要原文究竟寫的是「**誤差降幅（error reduction）** up to 80% and 67%」還是「**模擬／資料量降幅（simulation/data reduction）**」。
- **說明**：
  - **已確認部分**：`README.md:47` 把 `誤差降 67–80%` 與 `100× vs SPICE` 並列於 `GNN-based` 一列，確實找不到任何對應 `67–80%` 的 GNN 論文來源（`README.md:239` 引用的 GNN 論文 Ma et al. `arXiv:2312.12784` 僅提供 `100× vs SPICE` 與 `MAPE <= 0.95%`），該列確屬拼貼／誤植。
  - **尚待確認部分**：因缺 Tang 2025 逐字摘要原文，無法獨立證實清單所稱「Tang 2025 摘要寫『up to 80% and 67%』**誤差降幅**」（外部搜尋摘要反多稱其為模擬／資料量降幅）。請於筆電端開 `04_2025_Tang_KnowledgeTransferLibChar.pdf` 摘要原文核對 `80%` 與 `67%` 究係誤差降幅或模擬降幅。

---

### `[V-L4]` FAIL
- **證據**：
  1. **驗證清單原文**（`docs/review/AGY_VERIFY_FABLE_REVIEW_2026-12-17.md:96`）：
     `書目錯誤：DL-NLDM（*Alexandria Engineering Journal*）作者應為 Raslan & Ismail 2023，README.md（約 L235）與 docs/LITERATURE_NOTES.md L3 寫成 Klemme & Amrouch 2022`
  2. **本機檔案查核**：
     - `README.md:235-236`：`- Klemme & Amrouch, "Deep-learning cell-delay modeling for STA", 2022` + `<https://www.sciencedirect.com/science/article/pii/S2090447922001393>`（確實誤寫作者與年份）。
     - `docs/LITERATURE_NOTES.md:3-8`：`## Klemme & Amrouch - Deep-learning cell-delay modeling for STA`，L6 寫 `Venue: *Ain Shams Engineering Journal* (Elsevier)`，L7 寫 `2022`，L8 同上 PII（確實誤寫作者與年份；但期刊名 L6 原本寫的是 *Ain Shams Engineering Journal*）。
     - `docs/SELECTED_PAPERS.md:48-49`：已記錄修正為「Waseem Raslan 與 Yehea Ismail，正式卷期年份 2023，DOI 10.1016/j.asej.2022.101828」。
  3. **Crossref API 官方紀錄**（`https://api.crossref.org/works/10.1016/j.asej.2022.101828`）：
     - **Title**：`Deep-learning cell-delay modeling for static timing analysis`
     - **Authors**：`Waseem Raslan`, `Yehea Ismail`
     - **Container (Journal)**：**`Ain Shams Engineering Journal`**（DOI 前綴 `j.asej` 即 *Ain Shams Engineering Journal*，而非 *Alexandria Engineering Journal* `j.aej`）
     - **Volume / Issue / Article**：`Vol. 14, Issue 1, Article 101828`
     - **Published-print / Issued**：`[2023, 2]`（2023 年 2 月正式出刊；2022 年線上發表）
  4. **OpenAlex API**（`https://api.openalex.org/works/https://doi.org/10.1016/j.asej.2022.101828`）：同上確認作者 `Waseem Raslan, Yehea Ismail`、Vol. 14 Issue 1、101828。
- **說明**：**判定 FAIL 是因為驗證清單 V-L4 自身將期刊名誤寫為 `*Alexandria Engineering Journal*`**，與 Crossref/Elsevier 官方紀錄 **`Ain Shams Engineering Journal`** 矛盾（Fable 報告 §2.5 B1 原寫 *Ain Shams Eng. J.* 14(1) (2023) 101828 是正確的，誤植發生在轉寫驗證清單 V-L4 時）。至於 V-L4 其餘主張——`README.md:235` 與 `docs/LITERATURE_NOTES.md:3` 誤植為 Klemme & Amrouch 2022、真正書目應為 **Waseem Raslan & Yehea Ismail, *Ain Shams Engineering Journal*, Vol. 14, Issue 1, 101828 (2023), DOI: 10.1016/j.asej.2022.101828**——則完全屬實。建議修正驗證清單 V-L4 期刊名並同步修正 `README.md:235` 與 `docs/LITERATURE_NOTES.md:3,7`。

---

### `[V-L5 / B1]` PASS
- **證據**：
  1. `docs/LITERATURE_NOTES.md:3,7` 確為 `## Klemme & Amrouch - Deep-learning cell-delay modeling for STA` 與 `Publication year recorded by the project: 2022`。
  2. `docs/SELECTED_PAPERS.md:48-49` 確已記錄修正備註。
  3. Crossref API（`10.1016/j.asej.2022.101828`）與 OpenAlex 100% 證實 Fable B1 的正確書目：`Waseem Raslan, Yehea Ismail`, *Ain Shams Engineering Journal*, Vol. 14, Issue 1 (Feb 2023), 101828。
- **說明**：Fable B1 所指錯誤位置、問題描述與正確書目（作者、期刊、卷期 14(1)、年份 2023、篇號 101828、DOI）全數吻合。

---

### `[V-L5 / B2]` PASS
- **證據**：
  1. `README.md:235-236` 確為 `- Klemme & Amrouch, "Deep-learning cell-delay modeling for STA", 2022` + `<https://www.sciencedirect.com/science/article/pii/S2090447922001393>`。
  2. Crossref API（`10.1016/j.asej.2022.101828`）證實正確作者為 Waseem Raslan & Yehea Ismail，正式出刊年份為 2023（Vol. 14, Issue 1, 101828）。
- **說明**：Fable B2 所指 `README.md:235` 錯誤與正確書目完全屬實。

---

### `[V-L5 / B3]` 待確認
- **證據**：
  1. **外部書目實查（Crossref API + OpenAlex + Semantic Scholar）**：DOI `10.1016/j.mejo.2024.106542` 之正式書目確為 `Zhengguang Tang, Cong Li, Guangxin Guo, Mingyu Ma, Hailong You, Xiaoling Lin`, *"Knowledge transferring framework for cell library characterization"*, *Microelectronics Journal*, Vol. 156, 106542, Feb 2025（online Dec 2024），期刊確為 MEJ 而非 *Integration*。與 Fable §2.1、B3 給出的正確書目完全一致。
  2. **桌機本機缺檔**：桌機無 `reports/NLDM 機器學習時序文獻.md`（LITREP），無法親自檢視 LITREP L37 原文是否寫「作者未確認、推測為 *Integration*」。
- **說明**：外部正確書目已 100% 驗證無誤；但因桌機缺少筆電限定檔 `reports/NLDM 機器學習時序文獻.md`，無法直接核對 LITREP L37 原文，故判 `待確認`。

---

### `[V-L5 / B4]` 待確認
- **證據**：
  1. **外部書目實查（Crossref API + `search_web`）**：DOI `10.1145/3689435` 之正式書目確為 `Deepthi Amuru, Raja Mavullu Vechalapu, Zia Abbas`, *"Transfer Learning Enabled Modeling Paradigm for PVT-aware Circuit Performance Estimation"*, *ACM Transactions on Design Automation of Electronic Systems (TODAES)*, Vol. 29, No. 6, Article 101, pp. 1–33, Nov 2024（online Oct 8, 2024）。與 Fable B4 給出的正確書目吻合。
  2. **桌機本機缺檔**：桌機無 `reports/NLDM 機器學習時序文獻.md`（LITREP）與 `DOWNLOAD_LOG.md`，無法親自核對 LITREP L38 與 `DOWNLOAD_LOG.md` #34 原文。
- **說明**：外部正確書目已證實；缺筆電端 LITREP 與 `DOWNLOAD_LOG.md` 原檔，故判 `待確認`。

---

### `[V-L5 / B5]` 待確認
- **證據**：
  1. **外部書目實查（Crossref API + `search_web`）**：DOI `10.1109/ACCESS.2021.3080294` 之正式書目確為 *"Cross-Corner Delay Variation Model for Standard Cell Libraries"*, *IEEE Access*, Vol. 9, pp. 72299–72315, 2021；完整作者共 **6 人**：`Kwangsu Kim, Byungha Joo, Young Min Park, Taeyang Jeong, Ki Tae Kim, Eui-Young Chung`。第一作者確為 **Kwangsu Kim**，Byungha Joo 為第二作者。
  2. **桌機本機缺檔**：桌機無 `reports/NLDM 機器學習時序文獻.md`（LITREP）與 `DOWNLOAD_LOG.md`，無法核對 LITREP L52 與 `DOWNLOAD_LOG.md` #25 原文。
- **說明**：外部書目（第一作者 Kwangsu Kim、共 6 人）已證實；缺筆電端 LITREP 與 `DOWNLOAD_LOG.md` 原檔，故判 `待確認`。

---

### `[V-L5 / B6]` 待確認
- **證據**：
  1. **外部書目實查（Crossref API + OpenAlex）**：DOI `10.1109/TCAD.2021.3124762` 之正式書目確為 *"MLCAD: A Survey of Research in Machine Learning for CAD Keynote Paper"*, *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, Vol. 41, No. 10, pp. 3162–3181, Oct 2022（Early Access 2021）；完整作者共 **7 人**：`Martin Rapp, Hussam Amrouch, Yibo Lin, Bei Yu, David Z. Pan, Marilyn Wolf, Jörg Henkel`（Crossref 記為 `Jorg Henkel`，OpenAlex 記為 `Jörg Henkel`），最後作者確為 Jörg Henkel。
  2. **桌機本機缺檔**：桌機無 `reports/NLDM 機器學習時序文獻.md`（LITREP）與 `DOWNLOAD_LOG.md`，無法核對 LITREP L133 是否漏列最後作者。
- **說明**：外部書目（7 人、最後作者 Jörg Henkel）已證實；缺筆電端 LITREP 與 `DOWNLOAD_LOG.md` 原檔，故判 `待確認`。

---

### `[V-L5 / B7]` 待確認
- **證據**：
  1. **外部書目實查（Crossref API + OpenAlex）**：DOI `10.1145/3658617.3697602`（*Proceedings of the 30th ASP-DAC*, Jan 2025, pp. 814–820，作者 `Jaeseung Lee, Sunggyu Jang, Jakang Lee, Seokhyeong Kang`；註：OpenAlex 誤將第二作者記為 Seokjin Jang，Crossref 官方紀錄為 `Sunggyu Jang`）。OpenAlex 摘要原文寫明：`It achieves a 31.5× faster runtime than conventional EDA tools`（證實論文本文加速比為 **31.5×**，與 Fable §2.1 所述「111.0 秒對 golden 約 3,500 秒（31.5 倍）」一致）。
  2. **本機交叉佐證（`docs/experiment-plan/RIDGEPLUS_SPEC.md:27,184`）**：`RIDGEPLUS_SPEC.md:27` 記錄 §4.2.1 消融結果「Ridge+ 相對 Ridge 最多降 MAPE 8.21%p」；但 **`RIDGEPLUS_SPEC.md:184` 同時揭露 Fable §2.1 引用的「test MSE 約 2.23 倍」本身在 LIBMixer 原文內文與 Table 5 之間就不一致**（「2.23×」只對得上 Train MSE 列的比值平均，而內文寫 test）。
  3. **桌機本機缺檔**：桌機無 `reports/NLDM 機器學習時序文獻.md`（無法核對 LITREP L11、L44 原文），亦無 `papers/LIBMixer_2025.pdf` 與投影片 `2025_Lee_LIBMixer_ASPDAC_slides.pdf` 可逐頁比對投影片數字（0.04×、27.7 秒對 7200 秒、0.28×）與論文表 5 數字。
- **說明**：外部摘要已證實 LIBMixer 論文加速比確為 `31.5×`；但因缺 LITREP、論文 PDF 與投影片 PDF，無法親自核對 LITREP L11/L44 及論文 vs 投影片各項數據，故判 `待確認`。另提醒：後續改引論文數字時，不可直接照抄 Fable §2.1 的「test MSE 2.23 倍」，須依 `RIDGEPLUS_SPEC.md:184` 親自核對 PDF Table 5。

---

### `[V-L5 / B8]` FAIL
- **證據**：
  1. **Fable B8 原文**（`docs/review/FABLE_REVIEW_THESIS_STATS_LIT_2026-12-16.md:153`）：
     `README.md L42–47 | 「DL-WFDM」與「GNN 誤差降 67–80%、100×」沒有出處 | 80% 與 67% 正好是 Tang 2025 摘要的數字（45 nm 與 14 nm）。[推測] 可能是誤植到 GNN 列。整張表建議刪除。`
  2. **本機 `README.md:42-47,235-240`**：L46 列 `DL-WFDM（波形編碼 + ANN）`，L47 列 `GNN-based（含 cell 拓樸） | 誤差降 67–80% | 100× vs SPICE`；L236 列 `S2090447922001393`（Raslan & Ismail 2023），L239 列 `arXiv 2312.12784`（Ma et al.）。
  3. **外部官方摘要直接反證「DL-WFDM 與 100× 沒有出處」**：
     - **Raslan & Ismail (2023)**（`10.1016/j.asej.2022.101828`，OpenAlex 官方摘要原文）：
       `Additionally, a novel DL waveform-delay model, DL-WFDM, models cell delays using encoded waveforms instead of delay and transition time. DL-WFDM outperformed DL-NLDM in maximum delay percentage errors.` → **`DL-WFDM` 有明確出處**，即 `README.md:236` 所列之同一篇論文！
     - **Ma et al. (`arXiv:2312.12784`)**（官方 arXiv API 摘要原文）：
       `Validation with 512 unseen technology corners and over one million test data points shows accurate predictions of delay, power, and input pin capacitance for 33 types of cells, with a mean absolute percentage error (MAPE) <= 0.95% and a speed-up of 100X compared with SPICE simulations.` → **`100× vs SPICE` 有明確出處**，即 `README.md:239` 所列之 GNN 論文！
     - 唯一在 GNN 論文找不到出處、疑由 Tang 2025（45 nm 80%、14 nm 67%）誤植到 GNN 列的項目是 **`誤差降 67–80%`**（且 Tang 2025 的 80%/67% 尚待回 PDF 確認係誤差降幅抑或模擬成本降幅，見 `[V-L3]`）。
- **說明**：**判定 FAIL**。Fable B8 將 `DL-WFDM`、`100×` 與 `誤差降 67–80%` 一概斥為「沒有出處」，與官方摘要矛盾——`DL-WFDM` 與 `100× vs SPICE` 皆有明確且已列於 `README.md` §7 的原始論文出處。建議修正 B8 的錯誤歸因：保留「刪除或重寫 `README.md:42-47`、移除無 GNN 出處的 `誤差降 67–80%` 並補上明確文獻標註」之處置建議，但撤回「`DL-WFDM` 與 `100×` 沒有出處」之說法。

---

### `[V-L5 / B9]` FAIL
- **證據**：
  1. **Fable B9 原文**（`docs/review/FABLE_REVIEW_THESIS_STATS_LIT_2026-12-16.md:154`）：
     `README.md L45 | DL-NLDM「~1.4%」 | LITREP L11 寫的是「對 SPICE 最高 1.4%」，是最大值不是平均。需對原文。`
  2. **本機 `README.md:45`**：`| **DL-NLDM**（MLP） | ~1.4% | 顯著提升 |`（桌機無 LITREP 無法檢視 LITREP L11 原文）。
  3. **外部官方摘要直接反證（Raslan & Ismail 2023, `10.1016/j.asej.2022.101828`, OpenAlex 摘要原文）**：
     `Our proposed deep learning non-linear delay model, DL-NLDM, technique outperformed 7×7 NLDM-LUT in average percentage errors with up to 1.4% error compared to SPICE and outperformed the non-standard 100×100 NLDM-LUT in maximum percentage errors.`
- **說明**：**判定 FAIL**。官方摘要原文清清楚楚寫的是 `in average percentage errors with up to 1.4% error compared to SPICE`——即 **「平均百分比誤差（average percentage errors）最高達 1.4%」**（跨測試對象之平均誤差上界為 1.4%），後半句才另提 `maximum percentage errors`（且未稱 1.4% 是 maximum error）。因此 Fable B9 依 LITREP L11 斷言「**是最大值不是平均**」與原文矛盾。建議修正說法為「平均百分比誤差最高 1.4%（average percentage error up to 1.4% vs. SPICE）」，並於筆電端開 Raslan & Ismail 2023 PDF 核對逐 cell 平均與最大誤差表；同步修正 LITREP L11 措辭。

---

### `[V-L5 / B10]` PASS
- **證據**：
  1. **本機 repo 確認確實混用三個版本**：
     - `README.md:239-240`：`arXiv 2312.12784`（`<https://arxiv.org/html/2312.12784v2>`）
     - `docs/SELECTED_PAPERS.md:12`：ASP-DAC 2024（`10.1109/ASP-DAC58780.2024.10473933`）
     - `docs/PAPER_DOWNLOAD_STATUS.md:14`：*Integration*（`10.1016/j.vlsi.2024.102316`）
     - `docs/literature/READING_PLAN_2026-12-05.md:16`：`Ma et al., arXiv 2023`
  2. **外部三版官方中繼資料實查（Crossref + OpenAlex + arXiv API）**：
     - **ASP-DAC 2024**（DOI `10.1109/ASP-DAC58780.2024.10473933`, pp. 472–477, Jan 2024）：
       - Title：`Fast Cell Library Characterization for Design Technology Co-Optimization Based on Graph Neural Networks`
       - Crossref / OpenAlex Authors（**4 人**）：`Tianliang Ma, Zhihui Deng, Xuguang Sun, Leilai Shao`
       - OpenAlex 摘要確含：`Validation with 512 unseen technology corners ... MAPE ≤ 0.95% and a speedup of 100X`。
     - **arXiv:2312.12784**（v1: 2023-12-20, v2: 2024-03-19）：
       - Title：`Fast Cell Library Characterization for Design Technology Co-Optimization Based on Graph Neural Networks`（與 ASP-DAC 2024 **相同**）
       - arXiv API Authors（**6 人**）：`Tianliang Ma, Guangxi Fan, Zhihui Deng, Xuguang Sun, Kainlu Low, Leilai Shao`
       - arXiv 摘要確含：`Validation with 512 unseen technology corners ... MAPE <= 0.95% and a speed-up of 100X`。
     - ***Integration* Vol. 101 (Mar 2025) 102316**（DOI `10.1016/j.vlsi.2024.102316`）：
       - Title：`Graph neural network based cell library characterization method for fast design technology co-optimization`（**題目不同的其實是這一版**）
       - Crossref / OpenAlex Authors（**5 人**）：`Tianliang Ma, Guangxi Fan, Xuguang Sun, Kain Lu Low, Leilai Shao`（較 arXiv 少 `Zhihui Deng`）。
- **說明**：Fable B10 的核心問題（專案混用三版、作者名單有異、需選定單一版本並標明 `512 corners, MAPE ≤ 0.95%` 出處）**完全成立（PASS）**。同時補充兩點細節更正供論文寫作參考：(1) 題目不同的是 ***Integration* 2025 版**，而非 Fable 括號內寫的「ASP-DAC 2024（題目不同）」；(2) 三版作者人數分別為 ASP-DAC 4 人、*Integration* 5 人、arXiv v2 6 人；(3) `512 unseen corners, MAPE ≤ 0.95%` 已由 OpenAlex 與 arXiv API 確認出自 ASP-DAC 2024 與 `arXiv:2312.12784` 摘要。

---

### `[V-L5 / B11]` PASS
- **證據**：
  1. **本機確認專案分指兩處**：`docs/literature/READING_PLAN_2026-12-05.md:17` 寫 `Bai et al., MLCAD 2024`（檔名 `08_2024_Bai_MLCAD2024_10740261.pdf`），`README.md:241-242` 寫 `arXiv 2505.10799`（桌機無 LITREP 與兩份 PDF）。
  2. **外部 API 實查直接確認兩者為同一篇論文，但發現作者名單差異**：
     - **`arXiv:2505.10799`**（published `2025-05-16`, updated `2025-05-23`）：官方 arXiv XML 明確內含 `<arxiv:doi>10.1109/MLCAD62225.2024.10740261</arxiv:doi>`，Title 為 `Cell Library Characterization for Composite Current Source Models Based on Gaussian Process Regression and Active Learning`，摘要數據為 `average absolute error of 2.05 ps and a relative error of 2.27% for current waveform of 57 cells under 9 process, voltage, temperature (PVT) corners with TSMC 22nm process... reduces the runtime to 27% and the storage by up to 19.5x`。
     - **IEEE / ACM MLCAD 2024**（Crossref `10.1109/MLCAD62225.2024.10740261` 及 `10.1145/3670474.3685965`, pp. 1–7, Sept 9, 2024）：Title 與 OpenAlex 摘要與 `arXiv:2505.10799` 逐字幾乎完全相同。
     - **須注意的作者清單差異**：IEEE 與 ACM Crossref 紀錄皆僅列 **3 位作者**（`Tao Bai, Zeyuan Deng, Peng Cao`），但 `arXiv:2505.10799` 列了 **7 位作者**（`Tao Bai, Junzhuo Zhou, Zeyuan Deng, Ting-Jung Lin, Wei Xing, Peng Cao, Lei He`）。
- **說明**：Fable B11 指出專案混寫 MLCAD 2024 與 arXiv 2505.10799 且尚未核對是否同篇，屬實（PASS）。本次外部 API 查證已直接確認兩者為同一篇（arXiv 綁定 MLCAD 2024 DOI），但因兩平台登錄的作者人數相差 4 人，仍建議於筆電端比對兩份 PDF 首頁作者名單後統一引用正式會議版（MLCAD 2024）；LITREP 寫法亦待筆電端確認。

---

### `[V-L5 / B12]` PASS
- **證據**：
  1. **本機確認**：`docs/literature/READING_PLAN_2026-12-05.md:21` 確實將題目截斷為 `"Efficient learning strategies…"`（備註：`docs/PAPER_DOWNLOAD_STATUS.md:12` 已記完整題名與 DOI `10.1109/TCSI.2022.3201431`）。
  2. **Crossref API 官方紀錄**（`https://api.crossref.org/works/10.1109/TCSI.2022.3201431`）：
     - Title：`Efficient Learning Strategies for Machine Learning-Based Characterization of Aging-Aware Cell Libraries`
     - Authors：`Florian Klemme`, `Hussam Amrouch`
     - Container：`IEEE Transactions on Circuits and Systems I: Regular Papers`
     - Volume / Issue / Pages / Issued：`Vol. 69, Issue 12, pp. 5233–5246, Dec 2022`
- **說明**：`READING_PLAN` 題目截斷屬實，且本次透過 Crossref 官方 API 獨立驗證了 Fable B12 原本從 Tang 參考文獻 [13] 二手轉引的書目完全正確（並補齊期數 Issue 12），可直接作為正式書目來源。

---

### `[V-L5 / B13]` 待確認
- **證據**：
  1. **本機確認**：`docs/PAPER_DOWNLOAD_STATUS.md:15` 確實僅列題目 `Efficient Aging-Aware Standard Cell Library Characterization Based on Sensitivity Analysis` 與 DOI `10.1109/TCSII.2022.3212123`，未列作者。
  2. **Crossref API 官方紀錄**（`https://api.crossref.org/works/10.1109/TCSII.2022.3212123`）：
     - Title：`Efficient Aging-Aware Standard Cell Library Characterization Based on Sensitivity Analysis`
     - Authors（6 人，**完全沒有 Klemme**）：`Xinfa Zhang, Zuodong Zhang, Yibo Lin, Zhigang Ji, Runsheng Wang, Ru Huang`
     - Container：`IEEE Transactions on Circuits and Systems II: Express Briefs`
     - Volume / Issue / Pages / Issued：`Vol. 70, Issue 2, pp. 721–725, Feb 2023`
  3. **桌機本機缺檔**：桌機無 `digest_thesis.md`，無法直接查驗 `digest_thesis.md §4a` 是否確實誤寫成「Klemme TCSII 2022（sensitivity）」。
- **說明**：外部書目（Xinfa Zhang et al., TCAS-II 70(2) (2023) 721–725，非 Klemme）與 `PAPER_DOWNLOAD_STATUS.md:15` 均已 100% 驗證；唯因桌機缺 `digest_thesis.md` 原檔無法查驗 §4a，故判 `待確認`。

---

### `[V-L5 / B14]` 待確認
- **證據**：
  1. **本機確認**：`docs/literature/READING_PLAN_2026-12-05.md:10-17` 八篇論文閱讀狀態全部為 `[ ]`；L34–41「每篇比較表」全部空白；L45–49「我的論文主張」全部空白。
  2. **桌機本機缺檔**：桌機無 `reports/NLDM 機器學習時序文獻.md`（LITREP），無法核對 LITREP L17–18 與 L160 原文。
- **說明**：`READING_PLAN` 全空已由桌機原檔確認；缺筆電端 LITREP 原檔以核對 L17–18、L160 矛盾原文，故判 `待確認`。

---

### `[V-L5 / B15]` PASS
- **證據**：
  1. `docs/PLAN_v4_HIERARCHICAL_MERGE_SIGNOFF.md:11` 原文：`- Inputs: 老師 2026-10-06 反饋、LIBMixer（ASP-DAC 2025, DOI 10.1145/3658617.3697602）全文精讀、`（檔案日期 2026-10-17）。
  2. `docs/literature/READING_PLAN_2026-12-05.md:10,34`（日期 2026-12-05）：LIBMixer 仍標 `[ ]`、`重讀 §4.1.3 Ridge／Ridge+ 定義（決定 M1-05）`，比較表該列空白。
  3. `docs/experiment-plan/RIDGEPLUS_SPEC.md:3,36-37,178-186`（日期 2026-12-17）：明確記錄至 2026-12-17 仍依賴文字抽取，且式 (1)、§3.2、Table 3–5 數值與不一致處仍列於 §6.2「須對照 PDF」。
- **說明**：`PLAN_v4_HIERARCHICAL_MERGE_SIGNOFF.md:11` 宣稱「LIBMixer 全文精讀」與後續多份專案文件顯示尚未完成逐頁精讀確有矛盾，完全由桌機本機 repo 檔案證實。

---

### `[V-L5 / B16]` PASS
- **證據**：
  1. `docs/SELECTED_PAPERS.md:9` 原文：Tang et al. 全文狀態欄寫 `待取得；出版社請求未回傳 PDF，OpenAlex/Semantic Scholar 未提供可用公開 PDF`。
  2. `docs/SELECTED_PAPERS.md:20` 原文：`LIBMixer 論文已依使用者要求加入 repository：[LIBMixer_2025.pdf](../papers/LIBMixer_2025.pdf)。`
  3. `docs/literature/READING_PLAN_2026-12-05.md:13,20` 原文：Tang 2025 已列於 `docs/literature/pdf/reading_list/04_2025_Tang_KnowledgeTransferLibChar.pdf`（註：筆電端、`.gitignore` 排除）。
  4. 桌機實查 `C:\Users\User\claude_project\nldm-ann\papers\` 目錄下**僅有 `README.md`**（無 `LIBMixer_2025.pdf`），且 `papers/README.md:5` 自陳 `File: papers/LIBMixer_2025.pdf（本機閱讀副本，不進 git；請依 DOI 或作者實驗室連結自行下載）`。
- **說明**：`docs/SELECTED_PAPERS.md:9,20` 與專案現行狀態（`READING_PLAN` 已列 Tang 本地路徑、`papers/` 不含 PDF 且 `papers/README.md` 明確說明不進 git）之過時與矛盾完全成立（PASS；註：Tang 實體 PDF 本體僅存筆電端，桌機無法直接檢驗該檔是否存在）。

---

### `[V-L5 / B17]` 待確認
- **證據**：
  1. **本機確認現行口徑**：`docs/PLAN_v4_REVISION_2026-12-11.md:364-402`（§H）已定案 E2 跨 VT 為唯一必做主軸；`docs/experiment-plan/EXPERIMENT_PLAN.md:15-17` 亦明載 Block 3–5（物理約束、Conformal、OpenSTA 驗證）改列「不做／選做」，基準為 4 個（`vt_ratio`、`ridge_log_quad`、Ridge+、`k=1` 照抄 reference，加 L1 MLP 共 5 個對手）。
  2. **桌機本機缺檔**：桌機無 `reports/NLDM 機器學習時序文獻.md`（LITREP），無法核對 LITREP L3 與 L177 是否仍以「三個賣點、五個 baseline」立論。
- **說明**：現行 v4 口徑已由桌機文件確認；缺筆電端 LITREP 原檔核對 L3、L177，故判 `待確認`。

---

### `[V-L5 / B18]` PASS
- **證據**：
  1. **本機 repo 檢索**：於桌機 repo 全部 `*.md`（排除本次審查報告）檢索 `Koehn`、`Efron`、`Holm`、`Davison`，命中數均為 0，證實專案追蹤文件內確無正式統計參考文獻出處（筆電端 `reports/` 與 `docs/literature/pdf/` 無法查驗「Koehn 2004 未取得」之本機狀態）。
  2. **外部五篇標準統計文獻實查（Crossref API + OpenAlex API + `search_web`）**：
     - **Efron (1979)**（Crossref 確認）：B. Efron, *"Bootstrap Methods: Another Look at the Jackknife"*, *The Annals of Statistics*, Vol. 7, No. 1, pp. 1–26, 1979, **DOI `10.1214/aos/1176344552`**。
     - **Koehn (2004)**（`search_web` 確認）：Philipp Koehn, *"Statistical Significance Tests for Machine Translation Evaluation"*, *Proceedings of EMNLP 2004*, pp. 388–395, ACL Anthology `W04-3250`（公開可免費取得）。
     - **Efron & Tibshirani (1993)**（Crossref 確認）：Bradley Efron & Robert J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall/CRC, 1993, **DOI `10.1007/978-1-4899-4541-9`**。
     - **Davison & Hinkley (1997)**（Crossref 確認）：A. C. Davison & D. V. Hinkley, *Bootstrap Methods and their Application*, Cambridge University Press, 1997, **DOI `10.1017/CBO9780511802843`**。
     - **Holm (1979)**（OpenAlex + `search_web` 確認）：Sture Holm, *"A Simple Sequentially Rejective Multiple Test Procedure"*, *Scandinavian Journal of Statistics*, Vol. 6, No. 2, pp. 65–70, 1979（JSTOR `https://www.jstor.org/stable/4615733`；註：實測 `api.crossref.org/works/10.2307/4615733` 回傳 `HTTP 404 Not Found`，因 JSTOR 該筆未註冊 Crossref DOI，引用時勿寫無效 DOI，改引卷期頁碼或 JSTOR URL）。
- **說明**：Fable B18 指出專案缺乏正式統計出處且建議之三筆文獻（Efron & Tibshirani 1993、Davison & Hinkley 1997、Holm 1979）皆經外部 API 實查真實存在，且已補齊 Efron 1979 正式 DOI 與 Koehn 2004 正式書目（PASS）。

---

### `[V-L5 / B19]` 待確認
- **證據**：
  1. **外部書目實查（Crossref API + OpenAlex API）**：DOI `10.1109/ICCAD.2017.8203889` 之正式官方紀錄為：
     - Title：`ASAP7 predictive design kit development and cell design technology co-optimization: Invited paper`
     - Authors：`Vinay Vashishtha, Manoj Vangala, Lawrence T. Clark`
     - Container：`2017 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)`（Nov 2017）
     - **官方頁碼：`992–998`**
  2. **桌機本機缺檔**：桌機 repo `*.md` 未收錄 Vashishtha ICCAD 2017 書目條目（應位於筆電端 `reports/` 或 `DOWNLOAD_LOG.md`），且無該文 PDF 首頁可供比對專案原記頁碼與官方 `992–998` 是否一致。
- **說明**：已由 Crossref / OpenAlex 官方 API 確認正確頁碼為 **`992–998`**（DOI `10.1109/ICCAD.2017.8203889`）；但因桌機無專案原記頁碼之檔案與本機 PDF 首頁，故判 `待確認`，待於筆電端比對即可結案。

---

### `[V-L6]` 待確認
- **證據**：
  1. **桌機本機檢查**：確認桌機無 `docs/literature/pdf/2016_Clark_ASAP7.pdf`（桌機 `docs/literature/` 僅存 `READING_PLAN_2026-12-05.md`；`docs/PAPER_DOWNLOAD_STATUS.md:19` 亦記錄當時未在該輪取得 PDF；`docs/review/PLAN_v4_REVISION_VERIFY_RESULT_agy_2026-12-14.md:67` 同樣確認該檔被 `.gitignore` 排除、僅存筆電）。
  2. **外部書目實查（Crossref + OpenAlex + Semantic Scholar API）**：DOI `10.1016/j.mejo.2016.04.006` 確認書目為 `Lawrence T. Clark, Vinay Vashishtha, Lucian Shifren, Aditya Gujja, Saurabh Sinha, Brian Cline, Chandarasekaran Ramamurthy, Greg Yeric`, *"ASAP7: A 7-nm finFET predictive process design kit"*, *Microelectronics Journal*, Vol. 53, pp. 105–115, July 2016（Semantic Scholar 顯示該文為 Hybrid OA `CCBYNCND`，PII `S002626921630026X`）。OpenAlex 摘要確認：`The transistor models support four threshold voltage (Vth) levels for both NMOS and PMOS transistors.`
  3. **外部 `search_web` 技術查證**：公開文獻與 ASAP7 技術資料一致佐證 Fable §2.1 對 Clark 2016 §6 的描述——ASAP7 提供四種 VT 元件（依驅動能力由高至低為 SLVT、LVT、RVT、SRAM）；一般低漏電元件主要透過**閘極功函數工程（work function engineering）**調變 $V_{th}$，而 **SRAM 元件額外移除 LDD（Lightly Doped Drain）implant**，藉此拉長有效通道長度 $L_{eff}$、抑制次臨界漏電與 **GIDL**，並降低 gate-to-drain/source **overlap capacitance**。
- **說明**：外部公開資料高度支持「SLVT/LVT/RVT 主要靠功函數區分、SRAM 額外移除 LDD implant 而為結構不同元件」之說法；惟依驗證清單 V-L6 要求（「找不到請回報『待確認』並寫明缺什麼」），因桌機缺少 `.gitignore` 排除的 `docs/literature/pdf/2016_Clark_ASAP7.pdf`，未能直接開啟 §6 原文與 Fig. 8 逐句核對原文用語與數據，故誠實判 `待確認`。待於筆電端（或透過該文 Hybrid OA 頁面）直接核對 §6 原文與 Fig. 8 後即可轉為最終定案。


---
