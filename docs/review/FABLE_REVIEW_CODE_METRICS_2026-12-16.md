> 來源：Fable 子代理唯讀審查（2026-12-16），依 Opus 摘要與原始檔核對產出。內容為審查意見，**不是使用者決定**；
> 已定案前提：macro R²、範圍=ASAP7 跨 VT、Ridge+ 未決。事實與推測已由審查者分開標示，採用前請回原始檔核對。

# 程式審查：正確性、可比性與重現性（plan-v4，2026-12-16）

- 審查方式：唯讀。讀了 `src/plan_v4_train.py`、`src/plan_v4_metrics.py`、`src/plan_v4_baselines.py`、`src/plan_v4_splits.py`、`src/plan_v4_features.py`、`scripts/plan_v4_m1.py`、`tests/test_plan_v4_train.py`、`tests/test_plan_v4_m1.py`（140–388 行），並唯讀解析 `experiments/plan_v4/m1/*/E2.jsonl` 與 `*_per_cell.csv` 驗算。
- 沒有執行 pytest、訓練或任何寫入專案的程式；HEAD 為 `e1724c6`。
- 標記：【事實】= 我在原始碼或結果檔中直接看到；【推測】= 推論，未實跑；【未確認】= 沒查到。
- 路徑相對於 `C:\Users\ruru8\claude_project\nldm_ann\`。
- 前提照錄：R² 一律 macro；E2 優先；Ridge+ 未決，本報告不代選。

## 總表

| # | 項目 | 嚴重度 | 一句話 |
|---|---|---|---|
| 1 | 洩漏檢查 | 結論屬實，無需改 | 正規化、選模、refit、校準 cell 排除都沒有用到 test |
| 2a | MLP 不存 test 預測與每 cell 表 | **必改** | 沒有預測檔就做不了 primary scope 與配對 bootstrap |
| 2b | L1 每 type 一個模型，macro 無法從 metrics.json 合併 | **必改** | 一個 cell 只屬於一個 type，但 E2 主表要全 163 cell 的 macro，必須先串接預測再算 |
| 3a | macro 的 group 定義 | 建議（寫清楚即可） | 實作與計畫一致；R² 的分母跨 corner、arc 混算 |
| 3b | NaN R² 被靜默略過 | 建議 | 目前實際資料 0 筆 NaN，但沒有計數欄 |
| 4a | E2 summary 的平均是 3:2 加權，SD 用 5 seed | **必改**（報表） | lgbm SRAM 折兩個驗證 VT 差 7 ps，主表數字受加權影響 |
| 4b | E1 `--seed` 與 `split_seed` 未檢查 | **必改**（兩行） | 跑錯不會報錯，validation 會和 M1 不同 |
| 4c | E3 未自動限定 type | 建議（E3 已降附錄） | 忘了 `--types` 會變成全域模型 |
| 4d | test 為空時不報錯 | 建議 | `test: null` 會靜默寫出 |
| 5 | refit 的 epoch 數 | 建議＋待使用者定規則 | 目前是單一驗證 VT 的 best_epoch；另有「更新步數變 1.5 倍」與「撞到 epoch 上限」兩個問題 |
| 6 | 測試缺口 | 2 項**必補**，其餘建議 | MLP test 標籤下毒、summary 聚合數學 |
| 7 | 加 M2-REF 與 Optuna | 架構要改 5 處 | 不需要改寫成 Lightning |
| 8 | 重現性紀錄 | 建議 | config 缺 manifest 雜湊、torch 版本、裝置名稱、dirty 旗標 |

---

## 1. 資料洩漏檢查：摘要的結論屬實

【事實】逐項核對：

- **正規化統計**：特徵 mean/std 只用 train 列 fit（`src/plan_v4_train.py:412`），target 變換只用 train 的 y（`:416`）。validation 與 test 只做 transform（`:414,418,541`）。`:542` 的 `tf.transform(y_test_raw)` 只取 clipped 列數，結果丟棄。
- **選模**：早停只看 validation MSE（`:292-301`）。`--no-test` 時 `test_idx` 為空陣列（`:391`），不讀 test 特徵也不讀 test 標籤（`:538`）。
- **refit**：只在 E2 且非 `no_test`、非 `no_refit` 時啟用（`:382`）。refit 在 train＋validation 上重新 fit 正規化與 target 變換（`:493-496`），訓練時不帶 validation（`:508`），所以 refit 階段沒有任何依 test 的選擇。
- **M1 選參**：Ridge 的 α 用 validation macro MAE（`scripts/plan_v4_m1.py:378-381`）；LGBM 的 4 組設定與早停都用 validation（`:413-423`）；refit 用 `best_iteration`（`:430`）。
- **校準 cell 排除**：`vt_ratio` 把校準 cell 的預測設為 NaN（`plan_v4_m1.py:480`），只評 `primary` 與 `common_ratio_sensitivity`（`:483-484`）。`primary` 遮罩排除 4 顆主校準 cell 與無 reference 的列（`:155`）。summary 會重查存檔內校準 cell 沒有有限預測（`:640-642`）。
- **E2 pin cap**：`select_columns` 以 assert 禁止 `pin_cap_own` 與 `related_pin_cap_missing`（`plan_v4_train.py:114-116`）；M1 呼叫同一函式（`plan_v4_m1.py:318`）。

【事實】實際結果佐證：`ridge_log_quad/E2.jsonl` 的 scope 列數為 all 1,494,402、primary 1,489,992、common 1,481,172，cell 數為 167、163、155，與計畫相符。

兩點補充，不算洩漏：

- 【事實】MLP 的選模指標（transform 後的 validation MSE，列加權）與 M1 的選模指標（validation macro MAE）不同。這是可比性問題，見 §7 的 Optuna 目標。
- 【未確認】`base_other` 是否含有隨 VT 變動的欄位（AGY V-B3）。我只看了 `src/plan_v4_features.py:66-81` 的分組邏輯與 `src/features.py` 的函式清單，沒有逐欄讀真實快取的 JSON。就程式看，`base_other` 是「扣除 arc、ordinal、pin_cap、pvt、vt one-hot 之後的全部」，屬於排除式定義；新欄位加進 `features.py` 會自動進入 `base_other`。

---

## 2. MLP 的 test scope 與預測存檔

### 2a. 不存預測、不存每 cell 表 — **必改**

【事實】
- MLP 的 test 列是「heldout VT 的全部列 ∩ `--types`」（`plan_v4_train.py:391`），對應 M1 的 `all`，不是 `primary`。
- 每 cell 表在 `:553` 被丟棄（`test_micro, test_macro, _ = ...`）。
- 輸出只有 `model.pt`、`metrics.json`、`config.json`（`:626-643`）。

這造成三個阻礙：

1. **不能和 `vt_ratio` 同 scope 比較**。`vt_ratio` 只有 `primary`（163 cell），沒有 `all`。
2. **做不了以 cell 為單位的配對 bootstrap**。配對需要兩個方法在同一批 cell、同一批列上的每 cell 誤差。M1 這邊已經有（`experiments/plan_v4/m1/<method>/E2_per_cell.csv`，含 `run_id, scope, cell_base, n, MAE, RMSE, R2…`），MLP 那邊沒有。
3. **事後補救要重新推論**。`model.pt` 有權重與正規化，可以補推論，但 GPU 上重算不保證逐位元相同，而且多一道出錯機會。

### 2b. L1 的 macro 不能從各 type 的 metrics.json 合併 — **必改**

【事實】L1 是每個 type 一個模型，一次 run 只有該 type 的 cell。主表的 macro 是全 163 cell 等權。

- macro MAE 可以用各 type 的 `macro × n_groups` 加權還原，但 `primary` scope 的排除（校準 cell、無 reference 的列）發生在 cell 內部的列層級，type 層級的 macro 無法扣掉這些列。
- macro R²、P99RE 同理，micro 指標更不行。

所以結論是：**必須先把各 type 的預測串成一條完整的 test 向量，再算指標**。

### 最小修法（兩處，不動訓練邏輯）

1. `run_training` 在 test 段落多存一個檔（`plan_v4_train.py:553` 附近）：
   `np.savez_compressed(out_dir / "test_pred.npz", rows=test_idx, pred=test_pred_ps)`。
   `rows` 是完整 index 的列號，和 M1 的 `.npz` 同格式（`plan_v4_m1.py:251`）。
2. 新增一支收集腳本（例如 `scripts/plan_v4_m2_collect.py`），每個（manifest, seed）做：
   - 讀該組合下所有 type 的 `test_pred.npz`，填進長度等於 manifest 全部 test 列的向量。
   - 斷言各 type 的 `rows` 互不重疊、聯集等於 `Scopes.test_rows(...)`。
   - 直接呼叫現有的 `Recorder.record(...)`（`plan_v4_m1.py:221`），`method="mlp_l1"`，`required=("all","primary")`。

這樣 MLP 會得到和 M1 完全相同的 jsonl、每 cell CSV 與 `.npz`，`summarize` 可以直接吃。scope 遮罩、指標函式、summary 數學都是同一份程式，口徑自動一致。

要注意的地方：
- 【事實】`expected_runs()`（`plan_v4_m1.py:554-564`）寫死了方法清單，`audit_records` 不會檢查 MLP 的完整性；收集腳本要自己檢查「86 type × 5 seed × 4 fold 都到齊」。
- 【事實】M1 的預測檔在桌機 F 槽（`<cache_dir>/m1_preds/`），筆電沒有。但每 cell CSV 已合併進 repo，配對 bootstrap 只需要每 cell 表，不需要原始預測。
- 配對 bootstrap 的單位建議：先對每個 cell 在各 seed 上取平均，再重抽 cell。原因見 §4a（seed 之間不獨立）。這屬統計設計，請另一位審查者確認。

---

## 3. macro MAE 與 macro R² 的實作

### 3a. group 定義 — 與計畫一致，建議在論文寫清楚

【事實】
- macro 是「每個 `cell_base` 算一次，再等權平均」（`src/plan_v4_metrics.py:93-111`）。M1 與 MLP 用同一個函式（`plan_v4_baselines.py:339`、`plan_v4_train.py:553`），AGY V-C6 的疑問可以結案：同函式、同 group。
- M1 選參用的 `macro_mae`（`plan_v4_baselines.py:56-61`）是另一份實作，數學等價（每 cell 的 MAE 再平均）。
- `cell_base` 不含 VT 後綴。E2 的 test 只有一個 VT，所以每 cell 的 R² 是「同一 cell、3 個 corner、所有 arc、rise/fall、49 個格點」混在一起算。E1 則再混 4 個 VT。

【推測】偏差方向：
- R² 的分母 SS_tot 含 corner 間與 slew/load 間的變異，這部分很大，所以每 cell 的 R² 會比「每張表各算 R²」高。這不是錯誤，但 R² 0.95 的意思是「解釋了跨 corner、跨負載的變異」，不代表表內形狀準確。
- macro MAE 沒有這個問題，建議主結論以 macro MAE 為主、macro R² 為輔。
- E3 每折只有 1 個 cell，「折內 macro」等於單一 cell 的值。

### 3b. NaN R² 被略過 — 建議

【事實】
- `R2` 在 SS_tot = 0 時為 NaN（`plan_v4_metrics.py:61`），macro 用 `mean(skipna=True)`（`:111`），NaN 的 cell 不計入，也沒有計數欄（只有 `n_groups_without_rel`）。
- `summarize` 用 pandas 的 `mean`，同樣略過 NaN（`plan_v4_m1.py:544,550`）。
- 實際資料：`ridge_log_quad`、`lgbm`、`vt_ratio` 的 E1 與 E2 每 cell 表共 23,702 列，**R² 為 NaN 的 0 筆**。所以目前的數字沒有被這條路徑影響。
- 同一批資料中 R² < 0 的有 30 筆，全在 `ridge_log_quad` 的 E2。REV §C-4 要求附錄列出這個數字，目前 summary 沒有輸出。

最小修法：在 `micro_macro_metrics_v4` 的 macro 加 `n_groups_R2_nan` 與 `n_groups_R2_negative` 兩個計數（`plan_v4_metrics.py:107-110`）。這兩欄不影響既有數值。

---

## 4. 可比性風險

### 4a. E2 summary 的加權與 SD — **必改（報表層）**

【事實】`validation_vt` 依 seed 的索引輪替兩個 VT（`src/plan_v4_splits.py:175-176`），5 個 seed 分成 3 個與 2 個。確定性方法因此每折只有 2 個不同結果，但 `summarize` 對 5 個 seed 取平均與 SD（`plan_v4_m1.py:546-548`）。

我從 `E2.jsonl` 直接讀到的 primary macro MAE（ps）：

| 方法 | 折 | 驗證 VT A（seed 11/37/71） | 驗證 VT B（seed 23/53） |
|---|---|---|---|
| lgbm | SRAM | 28.129 | 35.135 |
| lgbm | SLVT | 11.105 | 11.106 |
| ridge_log_quad | RVT | 9.208 | 9.719 |
| ridge_log_quad | SRAM | 19.172 | 18.987 |

兩個後果：

1. **平均是 3:2 加權，不是兩個驗證 VT 等權**。lgbm 的 SRAM 折，現行值為 30.93，等權為 31.63；外插平均現行 21.02，等權 21.37。差距不大，但主表數字取決於「哪個 VT 剛好分到 3 個 seed」這個無意義的因素。
2. **SD 不是 seed 變異**。lgbm 外插的 SD 1.919 可以由兩個值精確重現：差 3.503 × √0.3 = 1.919。它反映的是「換一個驗證 VT」的差異，而且用 n=5 的公式會比 n=2 的 2.477 小。

對 MLP 的影響：MLP 的 5 個 seed 會同時改變初始權重與驗證 VT，SD 混了兩種來源，和基準的 SD 不是同一種量，**不能並列比較**。

最小修法（只動 summary，不重跑）：
- E2 的彙總改成「先在同一驗證 VT 內對 seed 平均，再對兩個驗證 VT 等權平均」。
- E2 的 `macro_MAE_sd` 欄改名或移除，改報兩個驗證 VT 各自的值；不確定性交給 cell 配對 bootstrap。
- 改動後 M1 的 E2 主表數字會小幅變動（上面已算出 lgbm 的幅度），需要重新產生 `summary.md`。

### 4b. E1 的 `--seed` 與 `split_seed` — **必改（兩行）**

【事實】`resolve_split(index, manifest, seed)`（`plan_v4_train.py:377`）的 test 遮罩用 manifest 的 `split_seed`（`plan_v4_splits.py:146`），validation 遮罩用傳入的 `seed`（`:199`）。兩者不同時不會報錯。M1 由 `run_seeds` 保證一致（`plan_v4_m1.py:90-93`）。

另外兩個同類缺口：
- E1 有 r20 的 manifest（`E1_RATIOS = (0.2, 0.5)`），M1 只跑 r50（`plan_v4_m1.py:82-83`），MLP 不檢查。
- E1、E3 接受不在 `SEEDS` 裡的 seed；E2 會在 `SEEDS.index(seed)` 丟出看不懂的 `ValueError`。

最小修法（`run_training` 開頭）：
```python
if manifest["experiment"] == "E1" and seed != manifest["split_seed"]:
    raise ValueError("E1: --seed must equal manifest split_seed")
if seed not in SEEDS: raise ValueError(...)
```
r20 的檢查放在收集腳本即可。

### 4c. E3 未自動限定 type — 建議（E3 已降附錄）

【事實】`plan_v4_train.py:383-387`：`types` 為 None 時用全部 type。E3 忘了加 `--types` 會訓練出一個跨 type 的模型，再評 heldout cell，和 M1 的「只用該 type」不同（`plan_v4_m1.py:306`）。

最小修法：E3 且 `types` 為 None 時設為 `[manifest["topology_type"]]`；有給但不含該 type 時報錯。

### 4d. test 為空時靜默通過 — 建議

【事實】`plan_v4_train.py:538`：`len(test_idx) == 0` 時 `test_section` 維持 None，照樣寫出結果。E2 的 refit 仍會執行。打錯 type 名稱時會得到一個沒有 test 的「成功」run。

最小修法：`not no_test and len(test_idx) == 0` 時報錯。

### 4e. 其他

- 【事實】`out_dir` 已有結果時直接覆寫，沒有「已完成就跳過」的機制（`:626-643`）。2,000 個以上的 run 需要由排程器負責。
- 【事實】`metrics.json` 的 `validation` 區塊是第一階段模型的數字，`test` 是 refit 模型的數字。兩者不是同一個模型，欄位名稱沒有標示。報告時不要把 E2 的 val 與 test 當成同一模型的泛化落差。

---

## 5. refit 的 epoch 數

【事實】`refit_epochs = best_epoch`（`plan_v4_train.py:487`），來自本 run 單一驗證 VT 的早停結果。這符合 EXPERIMENT_PLAN 12-05 的鎖定規則，不符合 REV §B-2 的「各驗證折最佳 epoch 的中位數」。兩份文件誰為準需要使用者決定，我不代選。

另外有三個和規則無關的技術問題：

1. **更新步數會變多 — 建議揭露**。
   【事實】refit 的資料是 3 個 VT，第一階段是 2 個 VT，`micro_batch` 相同（`:508`），所以同樣的 epoch 數下，梯度更新次數約為 1.5 倍。
   【推測】在 lr 固定的情況下，refit 模型比第一階段選出的模型訓練得更久。方向上不太會傷害結果，但「用驗證選出的訓練量」並沒有原樣轉移。可以選擇維持現狀並寫進限制，或改成固定更新步數；這是方法選擇，請使用者決定。

2. **撞到 epoch 上限時沒有警示 — 建議**。
   【事實】M0-03 用預設 200/20/8192 時 14/15 個 run 的 best_epoch 落在 193–200（摘要 C8）。此時 `best_epoch` 是預算上限，不是驗證選出的值，refit 會繼承一個沒收斂的訓練量。
   最小修法：`metrics.json` 加 `hit_epoch_cap = (epochs_run == epochs)`，收集腳本統計比例。M2 的預算（200/20/8192 或 3000/150/1024）要在開跑前定案。

3. **epoch 數無法由外部指定 — 建議（做 Optuna 前必改）**。
   無論採哪條規則，內層多折驗證都需要「外部算好 epoch 數再傳進來」。目前沒有這個參數。
   最小修法：`run_training` 加 `refit_epochs: int | None = None`，有值時覆寫 `:487`。這一個參數同時支援「單一 VT」「兩折中位數」兩種規則。

【事實】refit 前重新 `seed_everything(seed)`（`:503`），初始權重與第一階段相同；但資料筆數不同，洗牌順序不同，這是預期行為。

---

## 6. 測試缺口

### 必補

1. **MLP 的 test 標籤下毒測試**。
   【事實】M1 有（`tests/test_plan_v4_m1.py:296-324`），MLP 沒有。現有測試只驗證 validation 離群值不影響正規化（`tests/test_plan_v4_train.py:202-256`）和 `--no-test` 不呼叫 test 推論。
   寫法：同一份合成快取做兩份，第二份把 test 列的 y 加 1000；E1 與 E2（含 refit）各跑一次，比對 `model.pt` 的 `state_dict`、`x_mean`、`target_transform` 完全相同。存了 `test_pred.npz` 之後可以直接比對預測。CPU 上同 seed 是確定的，可以用 `array_equal`。

2. **summary 聚合數學的數值驗算**。
   【事實】`summarize`（`plan_v4_m1.py:533-551`）只被端對端測試間接呼叫，沒有手算值對照。§4a 的加權問題就是這個缺口的結果。
   寫法：手寫一個小 DataFrame（2 折 × 5 seed，值已知），斷言 regime 平均、seed 平均、micro 的列加權合併。修 §4a 時同時加上「兩個驗證 VT 等權」的斷言。

3. **收集腳本的測試**（新增程式時一起補）。
   斷言各 type 的預測串接後，列號聯集等於 manifest 的 test 列、`primary` 的 cell 數為預期值、缺一個 type 會報錯。

### 建議

- macro R² 含 NaN cell 的行為（一個常數 cell 加一個正常 cell），並斷言新的計數欄。
- E1 `--seed` 不等於 `split_seed` 時報錯（配合 §4b）。
- E3 未給 `--types` 的行為（配合 §4c）。
- MLP 在 E2 下把 heldout VT 的 `pin_cap_own` 改掉、預測不變（目前只在 `select_columns` 層測過）。
- refit 的 `refit_epochs` 覆寫參數（配合 §5）。

### 可延後

- `--max-train-rows`、`--select-best last`、`signed_log` 與 `shifted_log` 的端對端訓練。
- CUDA 路徑、`plan_v4_m0_checks.py`、`plan_v4_preflight.py`。

【未確認】現有測試在目前環境是否全數通過：我沒有執行 pytest（唯讀限制，pytest 會寫快取與暫存檔）。

---

## 7. 加入「有 reference 的 MLP」與 Optuna：要改哪些點

結論：**不需要改寫成 PyTorch Lightning**。現有訓練迴圈只有 50 行（`plan_v4_train.py:255-307`），資料整份放在 GPU 上、用 `randperm` 切批；Lightning 的 DataLoader 與 Trainer 在這個用法下不會帶來好處，還會讓已通過審查的 refit 與正規化邏輯要重寫、重測。我沒有找到支持改寫的理由。

### 7.1 兩者共用的改動

1. **把 `run_training` 拆成「載入」與「訓練」兩段 — 做 Optuna 前必改**。
   【事實】每次呼叫都重讀 index parquet 並對全部列重算切分雜湊（`:365-381`）。完整資料是 5,978,980 列。
   【推測】每次 run 的固定開銷約數秒到數十秒；H1 的 40 trial × 8 type 加上最終 2,000 個以上的 run，這段開銷可能和訓練本身同量級。實際秒數未量測。
   最小修法：抽出 `load_context(cache_dir, manifest, seed)`，回傳 index、labels、mmap、欄位；`run_training` 接受一個可選的 context。對外行為不變，現有測試不用改。

2. **開放超參數**。
   【事實】模型支援 `dropout`（`src/models/mlp_nldm.py:116`），但 `_new_model` 沒傳（`plan_v4_train.py:430-434`）；loss 固定 MSE（`:271`）；沒有學習率排程（`:435`）。
   最小修法：`run_training` 加 `dropout`、`loss`（`mse`／`huber`）、`lr_schedule`（`none`／`cosine`），並寫進 `config.json` 與 `model.pt`。

3. **`refit_epochs` 覆寫參數**（見 §5 第 3 點）。

4. **存 test 預測**（見 §2）。

### 7.2 Optuna 專屬

- **目標值**：`metrics["validation"]["macro"]["MAE"]` 已經有了（`:480`），objective 直接回傳即可。注意它是「以 validation MSE 選出的那個 epoch」的 macro MAE；早停指標與調參目標不同，要在論文寫明，或把早停也改成 macro MAE（多一次 CPU 端的分組計算，每 epoch 都做會變慢）。
- **objective 必須固定 `no_test=True`**。現有測試已保證這個旗標下不讀 test（`tests/test_plan_v4_train.py:249-253`）。
- **剪枝需要每 epoch 回報**：`_train_epochs` 加一個可選的 `on_epoch(epoch, val_mse)` 回呼，由它丟出 `optuna.TrialPruned`。不需要動迴圈結構。
- **E2 內層驗證 VT 無法指定 — 必改**。
  【事實】驗證 VT 綁在 seed 上（`plan_v4_splits.py:175-176`）。REV §D-3 要輪流用兩個非參考 VT；目前只能靠換 seed（11 與 23）達成，這會同時改變初始權重。
  最小修法：`resolve_split` 與 `run_training` 加 `validation_vt_override`。

風險：
- **cosine 排程與 refit 的交互作用**。cosine 的週期若綁 `epochs`，refit 只跑 `best_epoch` 輪會停在排程中途；若按批次步進，refit 的步數是 1.5 倍（§5），排程形狀會不同。建議排程按 epoch 步進、週期固定為 `epochs`，refit 沿用同一條曲線的前 `best_epoch` 段。這要在加程式前先定。
- **批量是搜尋維度**：批量改變每 epoch 的更新次數，和 `patience`、`epochs` 上限交互作用。小批量會慢很多，H0 的計時試跑要涵蓋 2048。
- **GPU 上不保證逐位元重現**：`seed_everything` 沒有設定確定性旗標（`:37-42`）。同一組超參數重跑可能略有差異，TPE 的搜尋路徑因此不可重現。要把 study 存成 sqlite 並匯出全部 trial，論文引用存檔而不是「重跑可得」。
- **調參前後對照的公平性**：「調參前」若用 200/20/8192 而該組合沒收斂（摘要 C8），改善幅度會被放大。

### 7.3 M2-REF（有 reference 的 MLP）專屬

現有可重用的零件：`reference_values`（`plan_v4_baselines.py:269-274`）可取出同格點在 reference VT 的 delay；`Scopes.masks` 已有 `primary`。

需要改的點：

1. **額外輸入欄的注入點**。`run_training` 只會從快取取欄位（`:407-410`）。reference delay 依 manifest 的 `reference_vt` 而變（RVT 折用 LVT），不適合寫死進快取。
   最小修法：在切完列之後、正規化之前，對 train、validation、test 三組列各算一欄 `y_ref`（可取 `signed_log`），接在特徵矩陣後面。正規化仍走原本「只用 train fit」的路徑，不需要另寫。

2. **target 的形式**。若預測比值或殘差，反變換需要每列的 `y_ref`，`TargetTransform` 目前只支援全域的 mean/std（`:132-187`）。
   最小修法：不改 `TargetTransform`。在外層先算 `t = g(y, y_ref)`，對 `t` 做 zscore，推論後再用 `y_ref` 還原。形式（比值、log 差、殘差）與 Ridge+ 的定義連動，本報告不代選。

3. **reference VT 自己的列要怎麼處理 — 設計風險，需先決定**。
   【事實】訓練集包含 reference VT。這些列的 `y_ref` 就是自己的 y。
   - 若保留：輸入直接等於答案，模型在這些列上學到恆等映射。殘差或比值形式下它們是「VT 等於 reference 時修正量為零」的錨點，直接預測 y 的形式下則是退化樣本。
   - 若剔除：第一階段只剩 1 個訓練 VT（4 個 VT 扣掉 heldout、reference、validation）。此時 `vt_ordinal` 在訓練集內是常數，正規化後全為零（`:195` 把 std 設為 1），模型在第一階段學不到 VT 的影響，驗證 VT 上的早停訊號會很弱。
   兩種做法各有代價，必須在寫程式前決定並寫進計畫。

4. **reference 與 heldout 的相對位置**。【事實】`vt_ordinal` 是絕對位置；RVT 折的 reference 是 LVT，其餘折是 RVT（`plan_v4_splits.py:68`）。
   【推測】有 reference 的模型需要「目標 VT 相對於 reference VT 的位移」這類欄位，否則同一個 `y_ref` 欄在不同折代表不同東西。若跨折共用超參數，這點會影響結果。

5. **無對應的列**。【事實】RVT 折有 1,372 列沒有 LVT 對應，`reference_values` 回傳 NaN。
   訓練列若有 NaN 必須剔除，否則正規化與 loss 會變成 NaN。test 列的預測留 NaN，交給 `Recorder` 的 `required=("primary",)` 處理，做法與 `vt_ratio` 相同（`plan_v4_m1.py:475-477,489`）。

6. **Tier 的界線**。
   - Tier 2（不用校準 cell）：test 的 `y_ref` 來自 reference VT，屬於訓練資料，不碰 heldout VT 的標籤。下毒測試應該照樣通過，這條測試要補。
   - Tier 3（用校準 cell 在 heldout VT 的資料）：必須比照 `plan_v4_m1.py:480`，把校準 cell 的預測設為 NaN，並且只評 `primary`。此時「test 標籤下毒後預測不變」的測試要改成「只毒非校準 cell」。
   - 兩個 Tier 的 method 名稱要分開，避免在 summary 混成一列。

7. **只適用 E2**。E1 沒有 reference 的概念，`run_training` 要在 E1 開啟此選項時報錯。

---

## 8. 重現性紀錄 — 建議

【事實】`config.json` 記了 `git_commit`、seed、超參數、選用欄位（`plan_v4_train.py:597-624`）。缺少：

- manifest 檔案的 sha256（目前只存路徑字串，`:600`）。
- 工作樹是否有未提交的修改。
- `torch.__version__`、CUDA 版本、GPU 名稱。
- 快取 meta 的雜湊（只存 stem）。

【事實】`seed_everything`（`:37-42`）沒有設定 `torch.use_deterministic_algorithms` 或 cudnn 旗標；洗牌用裝置上的 `torch.randperm`（`:281`），CPU 與 GPU 的亂數序列不同。
【推測】同一台機器、同一版本下重跑大致可重現，跨機器或跨版本不保證。測試全在 CPU 上跑，不能代表 GPU 結果。

最小修法：在 `config_payload` 補上述四項。確定性旗標可以不開，但論文要說明「結果以存檔預測為準」。

---

## 建議的修改順序

1. 存 `test_pred.npz` ＋ 收集腳本（§2）；E1 seed 斷言與空 test 報錯（§4b、§4d）。
2. 補兩個必補測試（§6）。
3. 修 E2 summary 的加權與 SD，重產 `summary.md`（§4a）。
4. 由使用者決定：refit epoch 規則（§5）、M2 的訓練預算、M2-REF 對 reference VT 列的處理（§7.3 第 3 點）。
5. 之後才加 `load_context`、超參數開放、`refit_epochs`、`validation_vt_override`（§7）。
