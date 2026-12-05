# M1 審查結果（獨立審查：Claude subagent，2026-12-05）

審查對象：`docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md`、`src/plan_v4_baselines.py`、`scripts/plan_v4_m1.py`、`tests/test_plan_v4_m1.py`（分支 plan-v4）。
對照規格：`EXPERIMENT_PLAN.md`（共用規範、Block 1、Block 2）、`E2_calibration_cells.json`、`plan_v4_splits.py`、`plan_v4_train.py::select_columns`、`plan_v4_metrics.py`、`feature_cache_reference.json`、`manifests/`、`w1/cell_type_catalog.csv`。

驗證方式：逐行閱讀程式；`pytest tests/test_plan_v4_m1.py`（9 passed，67 s）；另在 scratchpad 寫探針腳本做以下檢查：(a) 把 test 列的 y 加 1000 後重跑 LUT / `ridge_fit_type` / `lgbm_fit_type`，預測完全不變；(b) 用 `data/processed/asap7_invbuf.parquet`（筆電上唯一的 ASAP7 真實資料，RVT 三個 corner）檢查不同 size 的 load 軸；(c) 截斷 jsonl 最後一行，看續跑行為；(d) RidgeFit 在完全共線欄位與 α = 1e-8 時的數值行為；(e) `predict_vt_ratio` 的 merge 順序；(f) 6M 列 split 計算的耗時估計。

## 總結：**需修正後 GO**

資料洩漏方面沒有發現問題：test-label 不變性探針三種方法都通過，E2 校準 cell 的排除也正確。主要問題是 **E3 Size Ratio 的定義在真實資料上執行不了**。ASAP7 的 load 軸會隨 drive size 平移，以數值 load 對應時，端點 fold 的對應率只有 0.71–0.86，手冊 M1-S3 的 0.95 停止條件幾乎一定觸發；就算不停，`size_matched` 評分範圍也會有系統性偏差。另外 jsonl 半寫入時續跑會直接 crash，而手冊又禁止手動修改結果檔，兩者衝突。這些修好之後可以執行。

---

## A. 資料洩漏

### 1. 訓練與選參是否碰到 test 列？ **PASS**
- Ridge：`RidgeFit` 只用 `design["train"]`（`scripts/plan_v4_m1.py:337`），alpha 由 validation 的 macro MAE 選（:339-342）；E2 refit 用 train+validation（:343-345），test 只做 predict（:346）。標準化參數取自 fit 列（`src/plan_v4_baselines.py:189-193`）。
- LightGBM：early stopping 用 validation（`plan_v4_m1.py:372-374`），組態以 validation macro MAE 選（:377-381），分箱 `reference=train`。
- LUT：用到 test 點的 slew/load 座標做 min-max 縮放（`plan_v4_baselines.py:105-106`），這是輸入，不是標籤，不算洩漏。
- 評分範圍：E2 的 `matched` 只依賴 reference VT（訓練資料）；E3 的 `size_matched` 只依賴訓練 sizes。都不依賴 test 標籤。
- 實測：把 test 列的 y 加 1000 後，LUT、`ridge_fit_type`（含 refit）、`lgbm_fit_type`（含 refit）的 test 預測完全相同。

### 2. E2 VT Ratio 校準 cell 是否在每個 scope 都被排除？ **PASS**
- `vt_ratio` 只評 `primary`（排除 4 顆主校準 cell）與 `common_ratio_sensitivity`（排除 12 顆聯集）（`plan_v4_m1.py:437-438`）。3 個敏感度變體只評 `common_ratio_sensitivity`。12 顆聯集的組成正確（:103-109，已對照 JSON 與 catalog，12 顆都在主線中，family 正確）。
- `Ridge` / `LightGBM` 的 `all` scope 包含校準 cell，這沒有問題，因為它們沒用到校準資料。
- 殘留風險（建議項，不影響正確性）：(i) `check.mae_finite`（:193）對 vt_ratio 是把校準 cell 的 in-sample 預測一起算進去，記錄在 jsonl 中容易被誤讀；(ii) `m1_preds/vt_ratio*/E2_*.npz` 存了校準 cell 的預測，之後做 paired comparison 時若忘了套 mask，就會把 in-sample 點拿來比。建議在 :432-434 之後把校準 cell 列的 pred 設成 NaN 再存。

### 3. E2 Ridge / LightGBM 的特徵是否只用 reference VT pin cap？ **PASS**
`per_type_runs` 用 `select_columns(cache.meta["groups"], manifest)`（`plan_v4_m1.py:279`）。E2 只加 manifest 的 `pin_cap_feature`（RVT fold 為 `pin_cap_ref_vt_lvt`，其他 fold 為 `pin_cap_ref_vt`，已對照 4 個 E2 manifests），而且 `select_columns` 會斷言 `pin_cap_own` / `related_pin_cap_missing` 不得出現（`plan_v4_train.py:113-116`）。`pvt`、`vt_onehot` 群組也被排除。

### 4. E3 Size Ratio 是否只用同 type 的訓練 sizes？ **資料來源 PASS；定義 FAIL**
- 資料來源正確：`train = type_rows[cells != heldout]`（`plan_v4_m1.py:138-141`），只用同 type 其他 sizes，沒用到 held-out size 的任何值。
- **定義在真實資料上不成立**：`SIZE_KEY`（`plan_v4_baselines.py:26-27`）以數值 load 對應，但 ASAP7 每個 size 的 load 軸不同。實測 `asap7_invbuf.parquet` 的結果：INVxp33/xp67 的 load 為 0.36–23.04，INVx1 為 0.72–46.08，INVx2/x3 為 1.44–92.16，INVx4/x5 為 2.88–184.32，INVx6/x8/x11 為 5.76–368.64，INVx13 為 11.52–737.28；BUF、CKINVDC 也一樣（slew 軸則都相同）。用 RVT 資料模擬 `size_scaling_predict` 的「≥ 2 個訓練 size」規則，端點 fold 的對應率如下：INV xp33/xp67/x13 為 0.857，BUF x2/x3 為 0.857，BUFx24 為 **0.714**，CKINVDCx5p33 為 0.857。3-size 的 AO/OA/SIMPLE types 只會更差。
- 後果：(i) 手冊 M1-S3（第 100-101 行）規定「低於 0.95 就停」，幾乎一定觸發；(ii) 若不停，`size_matched` 會被當成 E3 所有方法的主比較範圍（runbook 第 34 行），卻系統性地剔除端點 fold 最極端的 load 點（最難預測的點），使 E3 外插結果偏樂觀；(iii) 每個點擬合時實際用到的 size 集合不同，模型定義不一致。
- 合成測試沒有抓到這個問題，因為 `synthetic_index` 讓所有 size 共用同一組 `LOADS`（`tests/test_plan_v4_m1.py:22, 31-36`）。我用 load 軸隨 size 平移的合成資料重跑，3 個 fold 的對應率都只有 0.857。

### 5. LUT 用「所有非 test 點（含 validation）」當已知點，有問題嗎？ **PASS（附註）**
LUT 沒有可調參數，用所有非 test 點才是自然的定義，也符合計畫「同表訓練點插值」（validation 是從 train partition 切出來的）。附註：約 10% 的 E1 validation tables 中，ML / ANN 方法看不到這些表的非 test 點，LUT 卻看得到。這個不對等只會讓 LUT 變強，對論文主張來說是保守方向，但論文中應寫一句說明。

---

## B. 是否符合 EXPERIMENT_PLAN 鎖定規則

### 6. E2 refit **PASS**
- Ridge：選定 alpha 後，以 train+validation 重新標準化並重解（`plan_v4_m1.py:343-346`）。alpha 是乘在 X'X/n 上的 per-sample 罰則，n 改變時意義一致。
- LightGBM：用選定組態與 `booster.best_iteration` 在 3 個 VT 上重訓（:383-388）。若跑滿 5000 輪才停，LightGBM 4.x 的 early_stopping callback 仍會設好 `best_iteration`。
- 測試只檢查 `refit_train_plus_validation` 旗標（test:230-231），沒有驗證 refit 真的用了 validation 列（見第 19 項）。

### 7. 小 type validation 保底 **PASS**
`apply_type_validation_floor`（`plan_v4_baselines.py:65-85`）：只在該 type 沒有任何 validation 列時觸發；候選列為該 type 的 train 列；hash = `mix64(hash_pandas_object(TABLE_KEY) ^ seed ^ VALIDATE_SALT)`，salt 與 `validation_table_mask` 的常數相同（`plan_v4_splits.py:183`），取最小值所在整張表的 train 列改為 validation，test 列不變。與共用規範逐字一致。
附註：(i) `validation_floor_types` 列的是全資料集中缺 validation 的 types，E3 fold 記錄裡會出現與該 fold 無關的 types，只是資訊雜訊；(ii) `plan_v4_train.py` 目前**沒有**實作保底，M2 的 ANN 必須用同一函式，否則 baseline 與 ANN 的 validation 會不同（建議項）。

### 8. k_vt **PASS**
`POINT_KEY`（`plan_v4_baselines.py:23-24`）與 JSON 的 `match_key` 10 欄一致；`key_hash` 先把 slew/load 取 9 位小數，並把 -0.0 正規化（:49-52）；`delay_ref >= ref_floor_ps`，不對 heldout 篩選（:244）；組別取自 JSON 的 `family × table_type × corner`，取 median（:247）；對應率必須 = 1.0、組數必須 24 / 6，否則中止（`plan_v4_m1.py:427-431`）；reference key 重複時報錯（:287-291）。`predict_vt_ratio` 的 left merge 會保留左表順序（已實測），缺組時報錯。

### 9. E2 評分範圍 **PASS**
`primary = matched & ~cal_primary`、`all = 全部列`、`common_ratio_sensitivity = matched & ~cal_union`（`plan_v4_m1.py:150-155`），與 Block 2「主表 163 cells × reference 有對應；無 reference 方法另報 167 × 全部列；敏感度用排除所有候選後的共同 cells」一致。E2_RVT 的 1,372 列無對應列會從 primary 中排除，而 Ridge/LGBM 的 `all` 仍會評到這些列。
建議：目前不會斷言 3 個非 RVT fold 的 reference 對應率 = 1.0、RVT fold 恰好缺 1,372 列，也不會斷言 primary 的 `n_cells == 163`。這些值有記錄，但沒有被當成 GO 檢查。

### 10. E1 只跑 r50；E3 只跑 ≥ 3 sizes **PASS**
`load_manifests`（`plan_v4_m1.py:74-85`）。我實際載入 manifests 計數：E3 共 120 份，其中 ≥ 3 sizes 的有 76 folds / 17 types（42 interpolation、34 extrapolation；interpolation 中 AO、OA 各 2 folds）。E1 r50 有 5 份，`run_seeds` 只在 seed = split_seed 時執行。

---

## C. 新增的鎖定決定

### 11. LUT 改為 Delaunay 分段線性，命名 **CONCERN（可接受，需改名或註明）**
E1 每張表隨機留下約 25 點，完整格點 bilinear 確實無法定義，所以 Delaunay 分段線性加平面外插是合理的替代。不過計畫與 Table 1 寫的是「bilinear LUT」。建議論文與結果表統一稱為「LUT（分段線性內插，Delaunay）」，並在方法節說明這不是 STA 工具在完整表上的 bilinear；不然審稿人會預期一個 bilinear 結果。實作與手冊描述一致（k_extrap = 4，若共線就擴大，`plan_v4_baselines.py:119-130`）。另外，手冊第 73 行說 E1 seed 11「約 6 萬張表」，但 E1 會評全部 122,020 張表，數字應更正。

### 12. per-type（L1 粒度）而非全域模型 **CONCERN**
會被以 A1 質疑：全域 GBDT 能跨 type 共享資料，在 E2 / E3 這類跨條件場景可能比 per-type 更強，而特徵中已經有 type 描述子（logic_*、function_* 計數）。per-type 的理由（與 L1 只差模型類別）可以成立，但建議**在執行前就把一個附報鎖定**：全域單一 LightGBM（或 per-family，與 L2 同粒度），至少跑 E2 全 fold 與 E3，用同一組 4 組態網格與同樣的 refit 規則。記憶體可行（6M × 57 float32 ≈ 1.4 GB）。若結果出來之後才補，會像是看了結果才加的方法。

### 13. Ridge-log 主規格 quad、linear 附報 **PASS**
純線性 log 模型無法表達 slew × load 交互作用，quad 讓每個條件都有自己的二次曲面，是較誠實的對手。E1 約 57 欄，quad 後約 335 欄；type 內為常數的欄位，其交互項在標準化後會與 log 項完全共線，RidgeFit 可以處理（見第 16 項）。

### 14. LightGBM 網格與時間 **CONCERN**
- 強度：4 組態、lr 0.05、上限 5000 輪、early stop 100 是合理的小網格。建議記錄 `best_iteration` 是否等於 5000（目前只記錄數值），若很多 type 都碰到上限，代表上限有約束力。
- 時間：最大的 type AO333/OA333 各有 740,880 列，最小的 HB*、BUFx*f 只有 1,176 列。手冊 M1-S1 的 smoke 只跑 INV、NAND2、AOI22 這三個小 type，「正式約為 smoke 的 15–30 倍」的外推沒有根據。粗估 E1 若多數組態跑到上千輪，加上 E2 的 8 次完整計算（每次 4 組態 + refit）和 E3 的 380 runs，總時間可能遠超計畫的 CPU 6–10 h。
- 記憶體：Ridge quad 在 AO333 的 E2 refit（約 555k 列 × 335 欄 float64 ≈ 1.5 GB/份）時，`ridge_design` 的 `inter`、`hstack`，加上 `RidgeFit` 的 `x[:, keep]` 與 z 等暫存複本，峰值估計約 7–9 GB，高於手冊寫的 4–6 GB。桌機 RAM 沒有記錄在 preflight 中。

### 15. E2 相同 validation VT 的 seeds 共用計算 **PASS（需揭露）**
方法確實是確定性的（LightGBM 沒有 bagging、feature_fraction = 1、deterministic = True），重算結果會相同，共用不影響數值。但統計上 5 個 seed 只有 2 個不同值（11/37/71 一組、23/53 一組），seed 間 SD 只反映 validation VT 的選擇；E1 / E3 的 baseline seed 變異也只來自 validation split。論文必須揭露：(i) baseline 的 seed 變異只代表 split 變異；(ii) 以（seed × fold）為配對單位做 ANN vs baseline 的 CI 時，baseline 端有重複值，自由度被高估，應改用 fold 層級或 cell cluster bootstrap 做主推論。

---

## D. 正確性與可重現性

### 16. RidgeFit 特徵分解的數值風險 **PASS**
在標準化欄位上，X'X/n 的對角為 1，最大特徵值 ≤ 欄數；α ≥ 1e-8 讓有效條件數 ≤ 約 3e10，float64 足夠。實測完全共線（常數 × log 項）加 α = 1e-8 時，最小特徵值約為 -1.4e-15（已被截為 0），係數最大約 0.13，各 α 的預測都穩定。負的特徵值有被 `np.maximum(…, 0)` 截掉。測試 `test_ridge_recovers_linear_model` 也有涵蓋常數欄位被捨去。

### 17. jsonl append 與續跑 **FAIL**
- **半寫入**：若在 `stream.write`（`plan_v4_m1.py:221-222`）途中被中斷，最後一行會不完整，下次啟動時 `Recorder.__init__` 的 `json.loads`（:181-183）會拋出 `JSONDecodeError`，**整個指令無法續跑**（已實測）。手冊第 21 行又禁止手動改結果檔，兩者衝突。`cmd_summary` 也一樣（:472、:539）。LightGBM E1 的單行 info 含 86 types × 4 trials，行並不短。
- **per_cell CSV 重複**：寫入順序是 npz → per_cell CSV（:219）→ jsonl（:221）。若在 CSV 寫完、jsonl 寫入前中斷，重跑時 CSV 會多一份該 run 的列。
- **重複 run 被遮蔽**：若同一方法被兩個程序同時執行（例如手冊建議分 `--exp` 跑時誤開兩個視窗），jsonl 會出現重複 run_id。`cmd_summary` 的 `drop_duplicates`（:527）會讓 run 數看起來齊全，而 `summarize` 卻把重複列算兩次。

### 18. summary 的 GO 檢查是否足以滿足 M1 GO **CONCERN**
目前的檢查有：run 數、metrics 是否有限、由 npz 重算 MAE 與記錄比對、`all` 的 micro 比對。這只驗證了「存檔一致」，沒有驗證「評分範圍正確」或「沒有洩漏」。建議加入：(i) npz 的 `rows` 必須等於該 manifest 重新 `resolve_labels` 後的 test 列；(ii) E2 primary 的 `n_cells == 163`、common 的 `n_cells == 155`，vt_ratio 記錄中沒有 `all`；(iii) 每個 fold 的 reference 對應率符合預期（3 個 fold 為 1.0，RVT fold 恰好缺 1,372 列）；(iv) 偵測重複 run_id；(v) 列出所有 `clipped > 0` 的 run。此外，M1 GO 依計畫還需要 M1-05 Ridge+，所以 `M1 SUMMARY PASS` 不等於 M1 GO，手冊應註明。

### 19. 測試涵蓋度 **CONCERN**
現有測試涵蓋：signed_log、LUT 線性正確性與外插、Ridge 復原、quad 欄位、size law、k_vt、floor、端到端加 summary。缺少：
1. **size 依賴的 load 軸**（會直接抓到第 4 項的問題）；
2. **test-label 不變性測試**（把 test y 改掉，所有方法的預測不變；這是最直接的洩漏測試，我的探針已證實可行）；
3. reference 缺對應列的 E2 fold（模擬 E2_RVT）：主表排除、`all` 仍有預測；
4. refit 確實使用了 validation 列（例如比較 refit 與不 refit 的預測確實不同，或檢查 n_fit）；
5. jsonl 最後一行不完整時的續跑；
6. `--types` smoke 路徑（含不存在的 type 名稱，目前會在 `scope_metrics` 因空陣列出錯，訊息不清楚）；
7. E2 seed 共用時，`reused_from_seed` 的結果與獨立重算相同。

---

## 必改

1. **E3 Size Ratio 以數值 load 對應，在 ASAP7 上不成立。**`src/plan_v4_baselines.py:26-27, 268-284`；手冊 `docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md:34, 44, 100-101`。
   修正：對每個訓練 size，先在其表上以 log 軸分段線性內插 / 線性外插到 held-out cell 的 (slew, load)（可重用 `lut_predict_table(log_axes=True)`），再對所有訓練 sizes 擬合 delay = a + b/size。或改採格點序號對應（需在計畫中說明理由）。兩者擇一，並在執行前鎖定；`size_matched` 的定義與 0.95 停止條件也要一併修訂。另外補一個 load 軸隨 size 平移的合成測試。
2. **jsonl 半寫入導致無法續跑，per_cell CSV 與 jsonl 可能重複。**`scripts/plan_v4_m1.py:180-183, 219-222, 466-472, 527, 538-539`。
   修正：讀取時容忍並截掉不完整的最後一行（印警告後重寫檔案），或改成每個 run 一個 json 檔，用暫存檔再 rename 寫入。summary 依 run_id 對 jsonl 與 per_cell 去重，若有重複 run_id 就列入 problems。
3. **smoke 沒測到最大的 type，時間與記憶體外推沒有根據。**手冊 `docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md:67-76`（另見 `:19` 的 4–6 GB 估計）。
   修正：S1 的 `--types` 加入 `AO333`（或 `OA333`，740,880 列），記錄峰值記憶體（例如 `psutil` 或工作管理員）與每個 type 的秒數，以此估算正式時間；桌機 RAM 應寫入回報。

## 建議

1. 執行前鎖定一個全域（或 per-family）LightGBM 附報，用來回應 Anti-claim A1（第 12 項）。
2. 論文揭露 E2 seed 共用與 baseline seed 變異只代表 split 變異；ANN vs baseline 的主推論改用 fold / cell cluster 層級（第 15 項）。
3. summary 加入評分範圍檢查：npz rows = manifest test 列、E2 primary 163 cells / common 155 cells、reference 對應率、列出 clipped，並註明 `M1 SUMMARY PASS` 不等於 M1 GO（Ridge+ 尚未完成）（第 18 項）。
4. vt_ratio 存檔前把校準 cell 列的 pred 設成 NaN，`check.mae_finite` 改為只算 primary（`plan_v4_m1.py:193, 432-434`）。
5. 補上第 19 項列出的測試，尤其是 test-label 不變性測試。
6. 結果表與論文把「bilinear LUT」改稱「LUT（分段線性、Delaunay）」；更正手冊第 73 行「約 6 萬張表」為 122,020 張。
7. 記錄 LightGBM `best_iteration == LGBM_MAX_ROUNDS` 的 type 數。
8. E3 每個 fold × seed 都會在 6M 列上重算 `resolve_split` 與 floor（每次約 6 s，`plan_v4_m1.py:260-263`）。依 seed 快取 `validation_table_mask`（`resolve_split` 已支援 `table_val_mask` 參數），可省下約 1 小時。
9. `--types` 先檢查名稱是否存在於 `cache.type_rows`，不存在就明確報錯。
10. `l0_tables` scope 另外記錄 per-type（86 組）的 macro，與 L0→L1 gate 的口徑對齊（目前可由 per_cell 的 n 與 MAE 重算，但不直接）。
11. M2 的 ANN 訓練器（`plan_v4_train.py`）也必須呼叫 `apply_type_validation_floor`，否則 baseline 與 ANN 的 validation 會不同。
