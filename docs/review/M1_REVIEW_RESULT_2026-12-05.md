# 審查結論：PLAN v4 M1 基準方法（程式 + 手冊）

- **審查日期**：2026-12-05
- **審查者**：agy
- **對應請求**：`docs/review/M1_REVIEW_REQUEST_2026-12-05.md`
- **受審檔案**：
  1. `docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md`
  2. `src/plan_v4_baselines.py`
  3. `scripts/plan_v4_m1.py`
  4. `tests/test_plan_v4_m1.py`
- **核對背景規格**：`docs/experiment-plan/EXPERIMENT_PLAN.md`、`docs/experiment-plan/EXPERIMENT_TRACKER.md`、`experiments/plan_v4/E2_calibration_cells.json`、`experiments/plan_v4/manifests/*`、`experiments/plan_v4/w1/cell_type_catalog.csv`、`src/plan_v4_splits.py`、`src/plan_v4_train.py`、`src/plan_v4_features.py`、`src/plan_v4_metrics.py`。
- **狀態確認**：已確認 `experiments/plan_v4/m1/` 尚未產生任何結果；依指示本次審查未修改任何程式或手冊。

---

## 總結：**需修正後 GO**

整體實驗設計、切分與防洩漏架構、E2 三層資訊分級與評分範圍、E2 refit、小 type validation 保底、以及 `k_vt` / `k_size` 規則皆與 `EXPERIMENT_PLAN.md` 鎖定規格高度一致，**沒有結構性設計錯誤**（19 項中 **13 項 PASS、6 項 FAIL**）。

列為 FAIL 的 6 項（#2、#14、#16、#17、#18、#19）皆屬**執行前可在數十行內修完的高風險實作細節**，建議在跑出任何正式 M1 結果前一次補齊：

1. **VT Ratio 的 `.npz` / `check.mae_finite` 殘留校準 cell 預測（#2）**：`scopes` 內已完全排除校準 cell，但存供後續配對比較用的 `.npz` 仍保留了校準 cell 的有限預測值。
2. **LightGBM 漏設 `bin_construct_sample_cnt` 破壞大 type 的「不抽樣確定性」與 E2 seed 共用假設（#14）**：ASAP7 有 6 個 types（如 `AO333`、`OA333` 達 33 萬～55.5 萬列）超過 LightGBM 預設 `bin_construct_sample_cnt=200,000`，會依 `seed` 隨機抽樣建直方圖。
3. **`RidgeFit` 以 `X'X/n` 特徵分解搭配 `α = 1e-8` 且未截斷數值零空間（#16）**：`ridge_design("quad")` 存在必然的完全共線欄位，Gram 矩陣平方條件數後在 `1e-8` 處有捨入放大風險，改為 thin SVD + 零空間奇異值門檻即可根除。
4. **`Recorder` 寫入順序與半行 `.jsonl` 的中斷續跑風險（#17）**：`_per_cell.csv` 早於 `.jsonl` append 且 `.npz` 非原子寫入，中斷重跑可能造成 `_per_cell.csv` 重複列或 `JSONDecodeError`。
5. **`summary` GO 檢查存在漏網（#18）**：`drop_duplicates` 會掩蓋重複 `run_id`、未攔截 `--types` 殘缺煙霧測試混入、未重算核對 `vt_ratio` / `size_ratio` 主 scope 指標，亦未檢查 `MAE` 以外指標的有限性與防洩漏結構不變量。
6. **單元與端到端測試缺口（#19）**：需補上 test 標籤下毒（poison-label）、E2 `pin_cap_own` 下毒與部分 arc 無 reference、共線 `RidgeFit`、以及中斷續跑測試。

完成下方「必改清單」並通過 `pytest` 後，即可直接 **GO** 執行手冊 M1-S0 ～ M1-S7，無須二次架構審查。

---

## 逐項審查結果（1–19）

### A. 資料洩漏（最重要）

1. **PASS** — **任何方法的訓練、選參是否碰到 test 列**
   - 逐一追蹤所有方法：
     - **LUT**（`scripts/plan_v4_m1.py:241-248`、`src/plan_v4_baselines.py:90-154`）：`known = ~test[rows]`，`value` 僅以 `value[known]` 讀取，`value[~known]` 完全未被存取；無可調超參數（slew/load 軸縮放僅使用表格本身的查詢座標格點，不涉及標籤）。
     - **Split 與 Validation 保底**（`scripts/plan_v4_m1.py:259-263, 297`、`src/plan_v4_baselines.py:65-85`）：`resolve_split` 與 `apply_type_validation_floor` 僅將 `split == "train"` 的整張表轉為 `"validation"`，`"test"` 列嚴格不變；`part` 之 `train`、`validation`、`test` 互斥。
     - **Ridge-log**（`scripts/plan_v4_m1.py:329-352`、`src/plan_v4_baselines.py:184-205`）：`mean`、`std`、`keep`、`u_mean` 與 Gram 矩陣僅在 `train`（E2 refit 時為 `train + validation`）上計算；`alpha` 僅由 `validation` 的 per-cell macro MAE 選定。
     - **LightGBM**（`scripts/plan_v4_m1.py:361-395`）：`lgb.Dataset` 分箱邊界僅由 `x["train"]` 建立（`valid` 指定 `reference=train`），early stopping 與 4 組態選擇僅看 `validation`，E2 refit 僅用 `train + validation`。
     - **VT Ratio / Size Ratio**：分別僅用校準 cell（見 #2）與非 held-out 的同 type 訓練 sizes（見 #4）。
   - *防呆小建議*：`scripts/plan_v4_m1.py:331, 364` 目前寫 `y = {k: cache.y[v] for k, v in part.items()}`，雖然函式內從未讀取 `y["test"]`，改為只切 `("train", "validation")` 可從變數層級杜絕未來誤用。

2. **FAIL** — **E2 VT Ratio 校準 cell 是否只用於估 `k_vt` 並在每個 scope 排除評分**
   - **已通過部分**：`kvt_table`（`src/plan_v4_baselines.py:236-238`）只讀取 `cells`（校準 cell）在 `heldout_vt` 與 `reference_vt` 的資料。評分 `scopes` 方面（`scripts/plan_v4_m1.py:150-155, 437-438`），主方法 `vt_ratio` 僅評 `primary`（排除 4 顆主校準 cell）與 `common_ratio_sensitivity`（排除全部 12 顆候選校準 cell）；3 個敏感度變體僅評 `common_ratio_sensitivity`（因此 `two_per_family` 與 `x1_drive` 各自的校準 cell 也都被完整排除），`all` 已完全不會出現在 `vt_ratio*` 的 `scopes` 與 `E2_per_cell.csv` 中。
   - **FAIL 原因與位置**：
     - `scripts/plan_v4_m1.py:432-434`：`pred[matched] = predict_vt_ratio(...)` 仍對 `rows` 中**包含校準 cell 在內**的所有 `matched` 列算出了有限預測值；
     - `scripts/plan_v4_m1.py:189-194, 215-216`：`Recorder.record` 隨即將完整 `pred` 存入 `data/cache/plan_v4/m1_preds/vt_ratio*/E2_*.npz`，並把校準 cell 一併計入 `n_predicted` 與 `check.mae_finite`。
     - 檔案開頭註解（`scripts/plan_v4_m1.py:12-13`）明載 `m1_preds/*.npz` 供後續 M2 配對比較使用；若後續配對腳本直接對 `.npz` 取 `np.isfinite(pred)` 而忘記重套 `~np.isin(cells, cal_primary)`，校準 cell 就會在配對檢定中洩漏。
   - **修正方式**：在 `scripts/plan_v4_m1.py:434` 之後加一行 `pred[np.isin(cache.cells[rows], cells)] = np.nan`，使校準 cell 在 `.npz`、`n_predicted` 與 `check.mae_finite` 中一律為 `NaN`。

3. **PASS** — **E2 Ridge/LightGBM 的特徵是否只用 reference VT pin cap**
   - `scripts/plan_v4_m1.py:279` 直接沿用 `src/plan_v4_train.py:71-128` 的 `select_columns(cache.meta["groups"], manifest)`（預設 `vt_onehot=False`）。
   - 已核對 `experiments/plan_v4/feature_cache_reference.json` 與 4 份 `E2_*.json` manifests：E2 強制斷言不含 `pin_cap_own`、`related_pin_cap_missing`、`pvt` 與 `vt_onehot`，僅選入 `manifest["pin_cap_feature"]`（`E2_RVT` 為 `pin_cap_ref_vt_lvt`，其餘 3 個 folds 為 `pin_cap_ref_vt`）；其餘 `base_other`、`arc`、`ordinal` 欄位皆不含目標 VT 的特性化電容資訊。

4. **PASS** — **E3 Size Ratio 是否只用同 type 的訓練 sizes**
   - `scripts/plan_v4_m1.py:138-141` 限定 `type_rows = c.type_rows[manifest["topology_type"]]` 並篩選 `c.cells[type_rows] != manifest["heldout_cell_base"]`（已對照 `cell_type_catalog.csv` 驗證所有多 size types 內 `cell_base` 與 `size` 嚴格一對一無重複）。
   - `src/plan_v4_baselines.py:268-285` 對每個 `SIZE_KEY` 僅以訓練 sizes 最小平方擬合 $\text{delay} = a + b / \text{size}$；當 `var <= 1e-12 * sxx`（即該格點在訓練集中少於 2 個相異 size）時設為 `NaN`，完全不碰 held-out size 的標籤。

5. **PASS** — **LUT 用「該表所有非 test 點（含 validation）」當已知點是否構成問題**
   - **不構成問題，且實作上是唯一合理的定義**。原因有二：
     1. E1 的 `resolve_split`（`src/plan_v4_splits.py:179-200`）是以整張表為單位切出約 10% tables 作為 validation（這些表的 25 個非 test 點全數標為 `validation`，`train` 點數為 0）。LUT 若只用 `split == "train"`，將有約 12,200 張表完全沒有已知點而無法預測。
     2. LUT 無任何超參數或訓練輪數需由 validation 挑選；在 E1 所模擬的「每張 7×7 表僅量測 25 點、內插其餘 24 點」工業情境下，每張表的 25 個非 test 點本來就是全部可用量測點（Block 1 的 L0 MLP 同樣在每張表內使用全部 25 個非 test 點：20 train + 5 val）。讓 LUT 使用全部 25 個非 test 點完全不碰 24 個 test 點，且使 LUT 處於最有利、最強的基準地位（符合排除 Anti-claim A1 原則）。只需於論文 Table 1 註腳加一句說明即可。

---

### B. 是否符合 EXPERIMENT_PLAN 已鎖定規則

6. **PASS** — **E2 refit 實作是否正確**
   - `scripts/plan_v4_m1.py:300` 僅在 `exp == "E2"` 時傳入 `refit=True`，此時 `part["train"]`（2 個 VT）與 `part["validation"]`（1 個非 reference 訓練 VT）聯集恰好為全部 3 個訓練 VT。
   - **Ridge-log**（`scripts/plan_v4_m1.py:337-346`）：先於 2 個 VT 擬合並以 validation VT 選 `alpha`（因 `RidgeFit` 以 `z.T @ z / n` 正規化，`alpha` 具樣本數不變性，從 2 個 VT 擴至 3 個 VT 時正則化強度一致），再於 `train + validation` 重新標準化並重解後預測 `test`。
   - **LightGBM**（`scripts/plan_v4_m1.py:369-388`）：先於 2 個 VT 搭配 validation VT 選出最佳 `(target, num_leaves)` 與 `booster.best_iteration`（LightGBM 4.6 的 `early_stopping` callback 內建 `_final_iteration_check`，即使跑滿 `LGBM_MAX_ROUNDS` 未提前停止也會正確記錄最佳輪數），再於 3 個 VT 上重訓 `num_boost_round=booster.best_iteration` 輪後預測 `test`。（*小建議*：可在 `detail["chosen"]` 一併記入選中的 `best_iteration` 方便查閱。）

7. **PASS** — **「小 type validation 保底」的 hash、salt、選表規則是否與計畫逐字一致**
   - 對照 `EXPERIMENT_PLAN.md` 共用規範與 `src/plan_v4_baselines.py:19, 65-85`、`src/plan_v4_splits.py:182-184`：
     - `VALIDATE_SALT = 0x5641_4C49_4441_5445` 即 ASCII `"VALIDATE"`，與 `validation_table_mask` 完全相同；
     - 對無任何 `"validation"` 列的 `topology_type`，在該 type 的 `split == "train"` 列上計算 `_mix64(hash_pandas_object(TABLE_KEY) ^ seed ^ VALIDATE_SALT)`，將最小值對應之整張表的 `train` 列改為 `validation`（`test` 列不動），並將觸發保底的 types 寫入 `info["validation_floor_types"]`，逐字吻合。（註：E3 呼叫 `type_split` 時會對全快取 86 個 types 檢查保底，故 `E3.jsonl` 的 `validation_floor_types` 可能列出未被訓練的單 size 小 types，雖不影響 E3 目標 type 的訓練與預測，亦可考慮只記錄 `train_types` 內的保底結果。）

8. **PASS** — **`k_vt` 計算規則是否一致**
   - 核對 `src/plan_v4_baselines.py:20-24, 46-52, 232-248`、`scripts/plan_v4_m1.py:424-431` 與 `experiments/plan_v4/E2_calibration_cells.json`：
     - 10 欄對應鍵 `POINT_KEY` 完全一致；
     - `slew`、`load` 取 `np.round(..., 9) + 0.0`（9 位小數並消除 `-0.0` 雜湊差異）；
     - `use = matched & (y_ref >= 1.0)` 只篩 `delay_ref ≥ 1 ps`，不對 `delay_heldout` 篩選；
     - 依 `family × table_type × corner` 分 24 組（`single_inv_all_families` 為 `table_type × corner` 6 組）取 `delay_heldout / delay_ref` 中位數，且程式強制斷言校準 cell 對應率 `== 1.0` 及組數 `== 24`（或 `6`），不一致即中止。

9. **PASS** — **E2 評分範圍是否一致**
   - 實測核對 `cell_type_catalog.csv`（主線 167 顆 `cell_base`）與 `E2_calibration_cells.json`（主校準 4 顆，主校準與敏感度聯集共 12 顆）：
     - `primary`（`scripts/plan_v4_m1.py:153`）：排除 4 顆主校準 cell（163 顆）× `reference_vt` 有對應列，所有主方法（`ridge_log_*`、`lgbm`、`vt_ratio`）完全同一組列；
     - `all`（`scripts/plan_v4_m1.py:154`）：167 顆 × 全部 test 列（含 `E2_RVT` 無 LVT 對應的 1,372 列），僅無 reference 方法（`ridge_log_*`、`lgbm`）輸出；
     - `common_ratio_sensitivity`（`scripts/plan_v4_m1.py:155, 437-438`）：排除全部 12 顆候選校準 cell 後的 155 顆共同 cells × `reference_vt` 有對應列，同時對主 `vt_ratio` 與 3 個敏感度變體評分，完全符合敏感度對照規範，且輸出含 `reference_match_rate`。

10. **PASS** — **E1 只跑 r50、E3 只跑 ≥ 3 sizes（17 types / 76 folds）是否正確**
    - 已直接對 `experiments/plan_v4/manifests/` 實測驗證 `load_manifests`（`scripts/plan_v4_m1.py:74-91`）：
      - E1 篩出 `point_test_ratio == 0.5` 共 **5 份 manifests**，且 `run_seeds` 限制每份 manifest 只跑其對應的 `split_seed`（共 5 runs）；
      - E3 篩出 `len(type_sizes) >= 3` 共 **17 個 types、76 個 folds**（42 個 interpolation folds + 34 個 extrapolation folds；Ridge/LightGBM 為 `76 × 5 = 380` runs，`size_ratio` 為 76 runs），數量完全正確。

---

### C. 新增的鎖定決定

11. **PASS** — **LUT 改為 Delaunay 分段線性內插 + 平面外插（原始軸為主），命名為「LUT」是否恰當**
    - **非常恰當且比稱作 `bilinear` 更嚴謹**。標準雙線性內插（bilinear，$a + bs + c\ell + ds\ell$）僅定義於軸對齊矩形格點；E1 隨機留出約一半格點後，已知點呈不規則散佈，矩形四角常缺點，Delaunay 三角網格分段線性內插（$a + bs + c\ell$）搭配外凸包外局部最小平方平面線性外插（自動擴張鄰點數至不共線，且在 7×7 表留 25 點下必不全部共線）是數學上最自然的推廣。主規格採與 STA 工具一致的原始軸、`lut_linear_logaxes` 附報亦合理。
    - *文件一致性建議*：`EXPERIMENT_PLAN.md` 與 `EXPERIMENT_TRACKER.md` 舊文字仍寫 `bilinear LUT`，後續撰寫論文或整理文件時建議統一表述為「散亂格點線性內插 LUT（`lut_linear`，Delaunay 分段線性內插）」，一句話點明因 50% 隨機遮罩不具完整矩形子網格故不稱 bilinear，即可避免口試委員誤解。

12. **PASS** — **Ridge 與 LightGBM 採 per-type（L1 粒度）是否會被質疑未用最強全域 GBDT（Anti-claim A1）**
    - **M1 主規格維持 per-type（L1 粒度）無須修改**：
      - 對 `Ridge-log` 而言，86 個獨立 per-type 模型等價於允許所有參數隨 topology 自由變化並各自調 `alpha`，表達力**嚴格強於**單一全域模型；
      - 對 `LightGBM` 而言，在主線核心層級 L1 上採同粒度可乾淨隔離「MLP vs GBDT」的模型類別差異。
    - **潛在質疑點與建議附報**：當論文在 Block 1 討論 **L2（per-family，4 個模型）**，或在 Block 2（E2 跨 VT、或僅 24 張表的小 types）宣稱跨 topology 資訊共享的價值時，審稿人確實可能追問：「若讓 LightGBM 也跨 type 共享資料（L2 或 Global），表現是否會追上或反超？」
    - **具體建議（不阻塞 M1 現有執行）**：不建議跑單一 600 萬列 Global LightGBM（記憶體高且與 L2 粒度不對稱），建議在 M2 評估 L2 前後（或作為 M1 補充附報）加跑一組 **per-family（L2 粒度，4 個模型）的 LightGBM（僅 E1、E2）**。如此 `(L1 MLP vs L1 GBDT)` 與 `(L2 MLP vs L2 GBDT)` 兩層級皆完全對稱，可徹底封死 Anti-claim A1，且單一 family 最大列數（AO/OA）在 float32 下僅約 600 MB，桌機即可輕鬆跑完。

13. **PASS** — **Ridge-log 主規格為 `quad`、`linear` 附報是否合理**
    - **完全合理**。物理上 NLDM delay 在 $(\log \text{slew}, \log \text{load})$ 平面具顯著非線性曲率與 slew×load 耦合，且曲率隨 rise/fall、corner、VT 與輸入腳位變化。純線性 `ridge_log_linear` 強制所有條件共用平行平面，確實過弱；`ridge_log_quad` 為每組條件賦予獨立二次響應曲面，並由 validation 選 `alpha` 控制自由度，同時保留 `ridge_log_linear` 附報展示二次交互項增益，設計十分紮實。

14. **FAIL** — **LightGBM 4 組態網格、lr 0.05、最多 5000 輪、early stop 100 的強度與桌機時間**
    - **組態強度與時間評估（合理）**：`{raw, signed_log} × {63, 255}` 兼顧小 type（受 `min_data_in_leaf=20` 自動約束葉數防過擬合）與大 type（255 葉高容量），且讓驗證集自行決定 `raw` 或 `signed_log` 目標空間；`lr=0.05` × 5000 輪 + early stop 100 足夠收斂。全量 M1-S5 共 1,498 次 `fit_type`（6,680 次單一 `lgb.train`），約為 M1-S1 smoke（35 次 `fit_type`）的 20～40 倍，手冊先在 M1-S1 計時並支援 `--exp E3 / E1 / E2` 分段執行的設計很穩健。
    - **FAIL 原因與位置**：
      - `src/plan_v4_baselines.py:211-215` 的 `LGBM_BASE_PARAMS` 未指定 `bin_construct_sample_cnt`，LightGBM 預設值為 `200,000`；
      - 實測 `cell_type_catalog.csv`，ASAP7 有 **6 個大 types 訓練列數超過 20 萬列**（`AO333` 與 `OA333` 在 E1 train 達 333,396 列、E2 2-VT 達 370,440 列、E2 3-VT refit 達 555,660 列；`AO332`、`OA332`、`AOI333`、`OAI333` 在 E2 refit 達 277,830～310,464 列）；
      - 在這 6 個 types 上，`scripts/plan_v4_m1.py:366` 傳入的 `"seed": seed` 會驅動 `data_random_seed` **隨機抽取 20 萬列建立直方圖分箱**，直接違反手冊第 40 行「不抽樣（deterministic）」與第 42 行「E2 相同 split 結果與重算相同」的規格——若 E2 在 `s11` 完成後中斷重跑，`s37` 因 `memo` 為空而以 `seed=37` 單獨重算，在這 6 個 types 上會產生與不中斷時（複用 `s11`）不同的預測！
    - **修正方式**：在 `src/plan_v4_baselines.py:213` 的 `LGBM_BASE_PARAMS` 加入 `"bin_construct_sample_cnt": 1_000_000`（大於單一 type 最大 555,660 列，建箱僅多數毫秒），並於 `scripts/plan_v4_m1.py:371, 385` 建立 `lgb.Dataset` 時顯式傳入 `params=p`；同時建議手冊固定 `--threads`（或記錄實際執行緒數），確保跨次執行連浮點歸約順序也完全一致。

15. **PASS** — **E2 相同 validation VT 的 seeds 共用一次計算，統計上是否需在論文特別揭露**
    - 在修正第 14 項（補上 `bin_construct_sample_cnt: 1_000_000`）後，Ridge 與 LightGBM 在給定 validation VT 下確實完全確定性；將計算結果寫入全部 5 個 seeds 並標記 `reused_from_seed` 是正確做法，因為 ANN 的 5 個 seeds 同樣按 3:2（`11/37/71` vs `23/53`）對應這 2 個 validation VT，逐 `(fold, seed)` 與 ANN 配對相減時必須維持完全相同的 validation VT 權重。
    - **論文中必須明確揭露（建議寫入第 4 章實驗設定與 Table 2 註腳）**：
      1. E2 每個 fold 扣除 held-out VT 與 reference VT 後僅有 2 個訓練 VT 可供輪替驗證（`seeds 11, 37, 71` 共用第 1 個、`seeds 23, 53` 共用第 2 個）；
      2. 因 Ridge-log 與 LightGBM 為確定性演算法（無隨機初始化與 mini-batch 洗牌），每個 fold 實質上僅有 **2 個相異預測結果**（有效獨立實現數 $n_{\text{eff}} = 2$，而非 5）；
      3. 因此 Table 2 中確定性基準的跨 seed 標準差僅反映「2 個 validation VT 選擇（3:2 加權）」的敏感度，不可解讀為 5 次隨機訓練變異；且在計算 E2 paired CI 時應注意同 fold 內 seeds 非獨立（呼應 `EXPERIMENT_PLAN.md` 第 323 行待與指導教授確認之 cell-cluster bootstrap）。

---

### D. 正確性與可重現性

16. **FAIL** — **`RidgeFit` 以 `X'X/n` 特徵分解一次解所有 `alpha` 是否有數值風險（共線欄位、`α = 1e-8`）**
    - **確實存在數值風險**，位置在 `src/plan_v4_baselines.py:188-205`：
      1. **必然存在的完全共線與高度近共線欄位**：`select_columns` 同時選入 `is_rise`、`table_cell_rise`（兩者完全相等）與 `table_cell_fall`（$= 1 - \text{table\_cell\_rise}$），且 `sense_positive_unate + sense_negative_unate + sense_non_unate = 1`。在 `ridge_design("quad")` 乘上 5 個 log 項後，`Z` 必含數十個精確為 0 的奇異值。此外，E3 有 12 個 3-size types 在訓練與 validation 皆僅含 **2 個訓練 sizes**，`drive_strength` 與單級閘（如 `INV`、`NAND3`、`OR3`）的 `pin_cap_own` 在 2 點上高度近共線，而 E3 的 validation 取自同 2 個訓練 sizes，無法懲罰共線方向的對沖大權重。
      2. **Gram 矩陣平方條件數 + 未截斷零空間**：`gram = z.T @ z / n` 將條件數平方（$\kappa(Z^T Z) = \kappa(Z)^2$），float64 下零空間方向的特徵向量殘差可達 $\sqrt{\epsilon_{64}} \approx 1.49 \times 10^{-8}$，恰好大於最小正則化項 `alpha = 1e-8`；而第 201 行 `self.proj / (np.maximum(self.eigval, 0.0) + alpha)` **未將數值零空間特徵值截為 0**，會把捨入誤差除以 `1e-8` 放大 $10^8$ 倍。一旦 E2/E3 外插 test 列在近共線方向有微小偏移，預測就可能異常爆衝甚至觸發 `LOG_CLIP`。
    - **修正方式**：將 `src/plan_v4_baselines.py:196-202` 改為對 $Z / \sqrt{n}$ 做 thin SVD（或先 `q, r = np.linalg.qr(z / np.sqrt(n), mode="reduced")` 再對小矩陣 `r` 做 `np.linalg.svd`，耗時僅數毫秒且完全不平方條件數），設定標準奇異值門檻 `tol = max(z.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0)`，對 `s <= tol` 的零空間方向強制令權重為 `0.0`，其餘用 `s / (s * s + alpha)` 一次解所有 `alpha`。（另建議評估將 `RIDGE_ALPHAS` 上界由 `1e1` 延伸至 `1e2` 或 `1e3`，不增加 SVD 耗時，可防止 E3 高維二次項正則化卡在 `10.0` 邊界。）

17. **FAIL** — **結果 append 到 `.jsonl`、中斷後略過已完成 run 是否可能產生重複或半寫入紀錄**
    - **會**，位置在 `scripts/plan_v4_m1.py:180-184, 214-223, 527`：
      1. **`_per_cell.csv` 先於 `.jsonl` append 造成重複列**：第 215–222 行依序寫 `.npz`（直接寫目標檔名，中斷會留下半截損毀 zip）→ append `_per_cell.csv` → append `.jsonl`。若在第 220 與 222 行之間被中斷，重跑時因 `.jsonl` 尚無該 `run_id`，同一 `run_id` 會再次寫入 `_per_cell.csv` 產生重複列，且 `summary` 完全未檢查 `_per_cell.csv`。
      2. **半寫入 `.jsonl` 導致續跑崩潰**：E1/E2 的單行 JSON 含 86 個 types 的完整明細（單行約 25～40 KB，跨多個 I/O buffer），若寫入途中斷電或強殺留下未以 `\n` 結尾的半行，重跑時第 183 行 `json.loads(line)` 直接拋出 `JSONDecodeError`，而手冊第 0.3 節禁止執行者手動編修結果檔，會造成死結。
      3. **`summary` 的 `drop_duplicates` 掩蓋重複 `run_id`**：第 527 行 `runs = frame.drop_duplicates(["method", "experiment", "run_id"])` 會在計數前靜默去重，而第 495 行 `summarize(frame)` 卻未去重，一旦 `.jsonl` 出現重複 `run_id`（例如誤開兩個終端機同時跑），`summary` 會顯示 PASS 卻算出錯誤加權平均。
    - **修正方式**：
      - `.npz` 先寫入同目錄 `.tmp.npz` 再 `os.replace` 原子替換；
      - `Recorder.__init__` 讀取 `.jsonl` 時檢查原始 bytes 是否非空且以 `\n` 結尾，並對每行驗證 `json.loads`（若有未完成尾行則明確報錯提示或安全處理），同時檢查 `run_id` 無重複；
      - 先完成 `.jsonl` 寫入（或由於整個 M1 每個 `.jsonl` 與 `_per_cell.csv` 均小於 2 MB，以 `.tmp` + `os.replace` 原子更新，或在 `Recorder` 寫入時確保 `_per_cell.csv` 不含已存在／殘留之同 `run_id` 列）。

18. **FAIL** — **`summary` 的 GO 檢查是否足以滿足 M1 GO 條件「通過 metric 核對、無 NaN 或洩漏」**
    - `scripts/plan_v4_m1.py:522-552` 的現有檢查方向正確，但存在 **4 個具體漏洞**，尚不足以單獨把關 M1 GO：
      1. **重複紀錄未報錯**（第 527 行）：如 #17 所述，`drop_duplicates` 隱藏了重複 `run_id`（且未檢查 `_per_cell.csv` 是否有重複 `(run_id, scope, cell_base)`）。
      2. **非有限值只查 `MAE`**（第 532 行）：只檢查 `macro_MAE` 與 `micro_MAE`，未檢查 `SUMMARY_METRICS` 中的 `RMSE`、`P90RE_pct`、`P99RE_pct`、`R2` 是否皆為有限值。
      3. **未驗證預測列完整性與主比較 scope 重算**（第 536–551 行）：
         - 目前只拿 `.npz` 內存的 `rows` 自相比對 `r["check"]["mae_finite"]`。若有人誤將帶 `--types` 的 smoke 指令跑進正式 `experiments/plan_v4/m1/`（`scripts/plan_v4_m1.py:311-313` 會將 `rows` 裁成只有 3 個 types），`summary` 仍會印出 `M1 SUMMARY PASS`！必須核對 `np.array_equal(rows, scopes.test_rows(r["manifest"], manifest))`。
         - 對沒有 `all` scope 的 `vt_ratio*` 與可能有未對應點的 `size_ratio`，目前只核對了 `mae_finite`（在 #2 修正前甚至混入校準 cell），從未由 `.npz` 重算核對主比較 scope（E2 `primary` / `common_ratio_sensitivity`、E3 `size_matched`）的 micro 與 macro MAE。
      4. **缺少防洩漏結構斷言**：應在 `cmd_summary` 直接斷言：(a) `vt_ratio*` 的 `scopes` 絕不含 `"all"`，`vt_ratio_sens_*` 絕不含 `"primary"`；(b) `n_cells` 必須精確等於預期值（E1 `all` = 167、E2 `all` = 167、E2 `primary` = 163、E2 `common_ratio_sensitivity` = 155、E3 = 1）；(c) E2 的 `ridge_log_*` 與 `lgbm` 紀錄確認 `n_features` 與無洩漏欄位數一致。

19. **FAIL** — **測試是否涵蓋關鍵風險？缺什麼測試？**
    - `tests/test_plan_v4_m1.py` 結構清晰，已涵蓋線性曲面 LUT 內外插、常數欄捨去、`size_ratio` 反比律、`k_vt` 常數倍率、validation 保底與合成端到端流程，但**缺少以下 5 項針對真實失效模式的關鍵測試**：
      1. **Test 標籤下毒（Poison-label）零洩漏測試**：將 test 列的 `y` 加上極大擾動（例如 `+1e6`，`vt_ratio` 僅排除校準 cell），驗證 LUT、Ridge、LightGBM、VT Ratio（非校準點）、Size Ratio 的預測值完全不變。
      2. **E2 `pin_cap_own` 下毒、部分 reference 缺席與 `delay_ref < 1 ps` 門檻測試**：目前 `tests/test_plan_v4_m1.py:149-150` 令 `pin_cap_own == pin_cap_ref_vt`、所有 delay $\ge 4\text{ ps}$、且 reference 100% 匹配。應補測：(a) 將 held-out VT 的 `pin_cap_own` 設為 `1e9` 或 `NaN`，確認 E2 Ridge/LightGBM 預測完全不受影響；(b) 刪去部分 `reference_vt` 的 arc（模擬 `E2_RVT` 缺 1,372 列），確認 `primary` 與 `all` 分流正確；(c) 在校準 cell 放入 `delay_ref < 1.0` 且極端比值的格點，確認 `kvt_table` 有確實將其過濾；(d) 斷言存檔 `vt_ratio*.npz` 在校準 cell 列上皆為 `NaN`。
      3. **`RidgeFit` 完全共線欄位在 `α = 1e-8` 的穩定性測試**：在合成特徵中加入完全共線欄（如 `x[:, 2] = x[:, 0] + x[:, 1]`，模擬 `is_rise` / `table_cell_rise` / `table_cell_fall`）並對 test 做微小外插，確認 SVD 零空間截斷後係數穩定不爆衝。
      4. **LightGBM `bin_construct_sample_cnt` 確定性測試**：驗證在相同 E2 validation VT 下，不同 `seed`（如 `11` vs `37`）單獨執行產生的預測完全一致（可於測試中驗證 `LGBM_BASE_PARAMS["bin_construct_sample_cnt"] >= 1_000_000`）。
      5. **`Recorder` 續跑冪等性與 `summary` 異常攔截測試**：測試中斷重跑不會使 `_per_cell.csv` 列數倍增，以及當 `.jsonl` 出現重複 `run_id` 或混入 `--types` 子集 run 時，`cmd_summary` 必定 `FAIL`。

---

## 必改清單（執行 M1-S0 前必須完成）

1. **遮罩 `vt_ratio*` 在校準 cell 上的預測值**（對應 #2）
   - 位置：`scripts/plan_v4_m1.py:432-435`
   - 做法：算出 `pred[matched]` 後，立即將 `pred[np.isin(cache.cells[rows], cells)] = np.nan`，確保 `.npz`、`n_predicted` 與 `check.mae_finite` 絕不含校準 cell 預測。
2. **關閉 LightGBM 直方圖建箱抽樣以確保嚴格確定性**（對應 #14）
   - 位置：`src/plan_v4_baselines.py:211-215`、`scripts/plan_v4_m1.py:371, 385`
   - 做法：在 `LGBM_BASE_PARAMS` 加入 `"bin_construct_sample_cnt": 1_000_000`（高於最大單一 type 列數 555,660），並於 `lgb.Dataset(..., params=p)` 傳入 `params=p`。
3. **`RidgeFit` 改用 thin SVD（或 QR + SVD）並截斷數值零空間奇異值**（對應 #16）
   - 位置：`src/plan_v4_baselines.py:188-205`
   - 做法：避免直接對 `z.T @ z / n` 做 `eigh` 且不截零；改對 `z / np.sqrt(n)` 取奇異值分解，對 `s <= max(z.shape) * eps * s[0]` 的零空間奇異值令權重為 `0.0`，消除共線欄位在 `alpha = 1e-8` 下的捨入放大風險。
4. **強化 `Recorder` 原子寫入與 `_per_cell.csv` / `.jsonl` 一致性**（對應 #17）
   - 位置：`scripts/plan_v4_m1.py:180-184, 214-223`
   - 做法：`.npz` 經暫存檔 `os.replace` 寫入；確保中斷重跑不會在 `_per_cell.csv` 留下孤兒重複列，並檢查 `.jsonl` 無重複 `run_id` 與無半寫入尾行。
5. **補齊 `cmd_summary` 的 GO 檢查斷言**（對應 #18）
   - 位置：`scripts/plan_v4_m1.py:522-552`
   - 做法：(a) 禁止靜默 `drop_duplicates`，發現重複 `run_id`（含 `_per_cell.csv`）直接列入 `problems`；(b) 檢查 `SUMMARY_METRICS` 全部 `macro_*` / `micro_*` 欄位皆有限；(c) 核對 `.npz` 的 `rows` 與完整 manifest test 列完全一致（防 `--types` 混入），並重算核對各方法主比較 scope（含 E2 `primary`、E3 `size_matched`）的 micro/macro MAE；(d) 斷言 E2 各 scope 的 `n_cells`（167 / 163 / 155）與 `vt_ratio*` 排除規則成立。
6. **在 `tests/test_plan_v4_m1.py` 補上上述 5 項關鍵風險測試**（對應 #19）
   - 確認全部測試通過後再於桌機啟動 M1-S0。

---

## 建議清單（非強制阻塞，或屬後續 M2／論文撰寫事項）

1. **評估擴大 `RIDGE_ALPHAS` 上界**（`src/plan_v4_baselines.py:160`）：目前 `1e-8 … 1e1` 上界為 `10.0`；SVD 一次分解後多測幾個 `alpha` 幾乎零成本，若希望防止 E3 二次交互項在高共線下卡在 `alpha = 10.0` 上界，可在執行前考慮擴為 `1e-8 … 1e3`（若維持 `1e-8 … 1e1` 亦可在 M1-S7 回報中順便看選到 `10.0` 的比例）。
2. **防禦性移除未使用的 `y["test"]` 切片與補記 LightGBM `best_iteration`**（`scripts/plan_v4_m1.py:331, 364, 392`）：`ridge_fit_type` 與 `lgbm_fit_type` 只切 `("train", "validation")` 的 `y`；`lgbm` 的 `detail["chosen"]` 多記一個 `"best_iteration"` 方便日後診斷是否頂到 5000 輪上限。
3. **固定或記錄桌機 LightGBM 執行緒數**（`docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md` M1-S5）：`--threads 0` 在同一台桌機核心數固定時可重現，但在 `info` 中記錄 `os.cpu_count()` 或實際 `threads` 能讓跨機器重現紀錄更完整。
4. **規劃 L2（per-family）LightGBM 附報以徹底排除 Anti-claim A1**（對應 #12）：M1 主線維持 per-type 不變；後續在 M2 進入 L2（per-family，4 models）比較時，建議補跑一組 E1/E2 的 per-family LightGBM 作附報，使 L1 與 L2 兩個層級皆有同粒度 GBDT 對照。
5. **論文撰寫與文件用語同步**（對應 #5、#11、#15）：
   - Table 1 註腳說明 M1-01 為「散亂格點 Delaunay 分段線性內插 LUT（使用每張表全部 25 個非 test 量測點，無超參數）」；
   - Table 2 註腳與第 4 章統計節明確揭露 E2 確定性基準在 5 個 seeds 下僅有 2 個相異 validation-VT 實現值（3:2 配對權重，$n_{\text{eff}}=2$）；
   - 提醒 M2 階段：`src/plan_v4_train.py`（MLP 訓練器）目前尚未串接 `apply_type_validation_floor` 與 E2 兩段式 refit，進入 M2 前記得一併補齊以維持與 M1 完全對稱。
