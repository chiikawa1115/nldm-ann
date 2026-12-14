# PLAN v4 桌機流水作業手冊（2026-12-04）

給 GTX 1070 桌機（`DESKTOP-0P2BF8K`）上的執行者（人或 AI agent）閱讀。**由上往下照順序做，一次只做一個步驟。**
每個步驟都有「通過條件」；沒通過就照「失敗時」處理並**停下來回報**，不要跳到下一步。

- 分支：`plan-v4`
- Python：conda 環境 `nldm-v4`（`F:\ana\envs\nldm-v4\python.exe`）。以下指令的 `python` 都是指這個環境。
- 指令以 PowerShell 撰寫，在 repo 根目錄執行。
- 背景文件：`docs/experiment-plan/EXPERIMENT_PLAN.md`（規劃）、`docs/experiment-plan/EXPERIMENT_TRACKER.md`（進度）、
  `docs/PLAN_v4_GPU_HOST_RUNBOOK.md`（主機環境）。

## 0. 執行規則（每一步都適用）

1. **不可修改這 6 個凍結檔**：`src/features.py`、`src/global_engine.py`、`src/metrics.py`、`src/train_global.py`、
   `src/evaluate_global.py`、`src/run_generalization.py`。`tests/test_cached_pipeline.py::test_frozen_sources_and_baseline_untouched` 會檢查。
2. **不可 commit**：parquet、`data/cache/` 下任何檔案、`.pt`、`data/processed/asap7_nldm.metadata.json` 的變動。
3. **超參數與設定只能看 validation 決定，不能看 test。** M0 階段完全不計算 test 指標（M0-04 只看 train）。
4. 每個步驟的輸出 log 存到 `experiments/plan_v4/m0/logs/`（該資料夾會 commit，單檔不要超過 1 MB）。
   **不要用 `Tee-Object` 或 `2>&1 |`**：PowerShell 5.1 會把 log 存成 UTF-16，並把 Python 的 stderr 當成錯誤。
   一律用 `cmd /c "python ... > LOG 2>&1"`，之後用 `Get-Content LOG -Tail 30` 看結果，`exit=0` 才算程式正常結束。
5. 任何一步失敗：不要自行改程式「讓它通過」。把指令、完整錯誤訊息、`git status` 寫進
   `experiments/plan_v4/m0/FAILED_<步驟編號>.md`，commit 並 push 這個檔案，然後停止。
6. commit 不可加 `--no-verify`；push 前先 `git pull --rebase origin plan-v4`。

---

## 第一階段：M0-01 / M0-02（只執行既有程式，不寫新程式）

### S0. 同步程式並確認環境

```powershell
git status --short                 # 必須是乾淨的；不乾淨先停下來回報
git pull origin plan-v4
git log --oneline -1               # 應為本手冊所在的 commit 或更新
conda activate nldm-v4
python -m pytest tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py -q
New-Item -ItemType Directory -Force experiments/plan_v4/m0/logs | Out-Null
```

- **通過條件**：工作目錄乾淨；pytest 全部通過。
- **失敗時**：依規則 5 回報。

### S1. 重建 manifests 與 v4 特徵快取（M0-01、M0-02 本體）

```powershell
cmd /c "python scripts/plan_v4_w2.py > experiments/plan_v4/m0/logs/S1_plan_v4_w2.log 2>&1"; $code = $LASTEXITCODE; Get-Content experiments/plan_v4/m0/logs/S1_plan_v4_w2.log -Tail 30; "exit=$code"
```

- 預計 15–20 分鐘、峰值約 8 GB RAM。執行期間不要跑其他會吃 RAM 的程式。
- **通過條件**（全部要成立）：
  1. log 有 `[manifests] 137 written, test and validation group-disjoint`。
  2. log 最後一行是 `M0-01 PASS: zero feature conflicts on the full mainline (without pin cap: N rows, informational)`。
  3. `data/cache/plan_v4/` 出現新的 `features_79ae211cec38_<程式hash>.npy/.json/_target.npy/_index.parquet` 四個檔案。
- **失敗時**：
  - `M0-01 FAIL: feature conflicts remain: {...}`：快取已寫出，把衝突數字寫進 FAILED 檔並停止。
  - `AssertionError`（group 或 validation 交叉）：停止回報，不要改 `src/plan_v4_splits.py`。

### S2. 確認 manifests 只多了兩個允許的欄位

```powershell
cmd /c "python scripts/plan_v4_m0_checks.py manifest-diff > experiments/plan_v4/m0/logs/S2_manifest_diff.log 2>&1"; $code = $LASTEXITCODE; Get-Content experiments/plan_v4/m0/logs/S2_manifest_diff.log -Tail 30; "exit=$code"
git checkout -- data/processed/asap7_nldm.metadata.json 2>$null
git status --short
```

- 這個檢查拿重建後的 manifests 和 git 上的版本比較。（2026-12-04 起，E2 的 validation VT 會排除 reference VT，只影響這兩個新欄位的內容。）只允許新增 `validation_rule` 和 `validation_rows_by_seed`；
  其他欄位（例如 `test_rows`）有任何變動都算失敗。`L0_table_sample.csv` 必須一字不差。
- **通過條件**：最後一行 `MANIFEST-DIFF PASS`，且 `"only_allowed_fields_added": 137`。
  `git status` 只應出現 `experiments/plan_v4/manifests/` 和 `experiments/plan_v4/m0/` 的變動。
- **失敗時**：依規則 5 回報，附上 `problems` 列表。**不可 commit 這批 manifests。**

### S3. 統計近零 delay 列數（決定 1 ps 門檻是否成立）

```powershell
cmd /c "python scripts/plan_v4_m0_checks.py near-zero > experiments/plan_v4/m0/logs/S3_near_zero.log 2>&1"; $code = $LASTEXITCODE; Get-Content experiments/plan_v4/m0/logs/S3_near_zero.log -Tail 30; "exit=$code"
```

- 讀 S1 產生的 `_target.npy`，統計 |y| < 1 ps 的列數。結果寫到 `experiments/plan_v4/m0/near_zero_stats.json`。
- **通過條件**：`NEAR-ZERO PASS`，代表佔比 ≤ 1%，1 ps 門檻就此鎖定。
- **失敗時**（佔比 > 1%）：規劃寫明要重新檢討門檻。commit `near_zero_stats.json` 後停止回報。**不要自己換門檻值。**

### S4. 更新快取參考值並跑 preflight

```powershell
$stem = (Get-ChildItem data/cache/plan_v4 -Filter "features_*.json" | Sort-Object LastWriteTime | Select-Object -Last 1).BaseName
"stem=$stem"
Copy-Item "data/cache/plan_v4/$stem.json" experiments/plan_v4/feature_cache_reference.json
cmd /c "python scripts/plan_v4_preflight.py > experiments/plan_v4/m0/logs/S4_preflight.log 2>&1"; $code = $LASTEXITCODE; Get-Content experiments/plan_v4/m0/logs/S4_preflight.log -Tail 30; "exit=$code"
```

- 確認 `$stem` 的結尾和 S1 log 裡 `[cache] features_...` 那一行相同。
- **通過條件**：preflight 四項（dataset、manifests、cache、cuda）全部 PASS，並更新了 `experiments/plan_v4/preflight_DESKTOP-0P2BF8K.json`。
- **失敗時**：依規則 5 回報。

### S5. 第一批 commit（M0-01、M0-02 完成）

```powershell
git add experiments/plan_v4/manifests experiments/plan_v4/feature_cache_reference.json `
        experiments/plan_v4/preflight_DESKTOP-0P2BF8K.json experiments/plan_v4/m0
git status --short     # 確認沒有 parquet、data/cache、metadata.json
git commit -m "data(plan-v4): M0-01 PASS and M0-02 manifests with validation fields; near-zero stats"
git pull --rebase origin plan-v4
git push origin plan-v4
```

接著修改 `docs/experiment-plan/EXPERIMENT_TRACKER.md`：

- M0-01 → `DONE`，Notes 填：衝突數 0、`without pin cap` 列數、快取 stem、S1 耗時、|y| < 1 ps 的列數與佔比。
- M0-02 → `DONE`，Notes 填：137 份 manifests 已含 validation 欄位、manifest-diff PASS。
- M0-03、M0-04、M1-01、M1-02、M1-03、M1-04 的前置條件都已完成，狀態改為 `READY`；M1-05 改為 `BLOCKED (M1-01)`。

將 tracker 修改另外 commit：`docs(plan-v4): mark M0-01 and M0-02 done`，然後 push。

---

## 第二階段：補程式（新檔案，不動凍結檔）

### S6. 新增 v4 評分模組 `src/plan_v4_metrics.py`

`src/metrics.py` 是凍結檔，所以 1 ps 規則寫在新檔案裡。規格如下：

```text
NEAR_ZERO_PS = 1.0

regression_metrics_v4(y_true, y_pred, floor_ps=NEAR_ZERO_PS) -> dict
  輸入檢查與 metrics.regression_metrics 相同（同 shape、非空、全部 finite）。
  全部點：n, MAE, RMSE, R2（定義同舊版）, max_abs_error
  相對誤差定義：|y_pred - y_true| / |y_true|（×100 為 %）
  只在 |y_true| >= floor_ps 的點：n_rel, P50RE_pct, P90RE_pct, P99RE_pct, MAPE_pct
    （若沒有這種點，這幾個值為 NaN）
  只在 |y_true| <  floor_ps 的點：n_near_zero, near_zero_fraction, near_zero_MAE, near_zero_max_abs_error
    （若沒有這種點，MAE 與 max 為 NaN、n=0、fraction=0）
  不再輸出 sMAPE（避免與相對誤差規則混淆）。

micro_macro_metrics_v4(frame, true_col="y_true", pred_col="y_pred", group_col="cell_base",
                       floor_ps=NEAR_ZERO_PS) -> (micro, macro, per_group)
  micro：全部點一起算 regression_metrics_v4。
  per_group：每個 group 各算一次。
  macro：per_group 各指標欄平均（skipna）；group_col、n、n_rel、n_near_zero 這些計數欄不平均。另外輸出 n_groups 與
         n_groups_without_rel（沒有任何 |y| >= 1 ps 點的 group 數）。
```

新增 `tests/test_plan_v4_metrics.py`，至少包含：

1. 已知輸入的手算結果：`y_true=[0.5, 2, 4]`、`y_pred=[1.5, 2.2, 3]`，則 MAE = 0.7333…、`n_rel = 2`、
   `n_near_zero = 1`、`near_zero_MAE = 1.0`，且 P99RE 只由 0.1 與 0.25 兩個相對誤差計算。
2. 負的 y_true（例如 -0.3）歸入 near-zero，不會產生負的相對誤差。
3. 全部都是 near-zero 時，相對誤差欄位是 NaN，程式不崩潰。
4. macro 的 `n_groups_without_rel` 計數正確。
5. 呼叫 `regression_metrics_v4` 後，`src/metrics.py` 的 SHA-256 不變（直接跑 `test_frozen_sources_and_baseline_untouched` 即可）。

```powershell
python -m pytest tests/test_plan_v4_metrics.py tests/test_cached_pipeline.py::test_frozen_sources_and_baseline_untouched -q
```

- **通過條件**：全部通過。
- commit：`feat(plan-v4): near-zero aware metrics (|y| >= 1 ps for relative errors)`，然後 push。

### S7. 文件小修正

1. `docs/BUF_EXTRAPOLATION_FAILURE_MODE_2026-12-03.md`：「未驗證」一節中寫「`model.pt` 是否可載入……尚未驗證」那一行，
   改成「已驗證：重評與 `metrics.json` 逐位元一致，見 `docs/SESSION_HANDOFF_2026-12-03.md` 1.A」。
2. `docs/RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md` 最上方加一段「2026-12-04 註記」，寫明三點：
   - 舊 v1 的 ANN 訓練只在每 250k 列的區塊內洗牌，而且 `patience=8`，會太早停止，所以 ANN 數字偏悲觀。
   - seed 23 在改成整份資料一起洗牌後，macro MAE 從 33.25 降到 13.41 ps。這是在 test 上比較的診斷，不是選模型的依據。
   - v1 只作為歷史背景（tracker PRE-03），不重跑。若論文要引用 v1 數字，須先問使用者。
- commit：`docs: mark model.pt verified; note v1 shuffle caveat`，然後 push。

### S8. v4 GPU 訓練器 `src/plan_v4_train.py` 與 M0-04 tiny overfit

目的：v4 的 L0/L1/L2 都用這支訓練器。它沿用 `src/train_global_cached.py` 已驗證的兩個做法：快取整份放在 GPU 上，以及每個 epoch 用 `torch.randperm` 把所有訓練列一起洗牌。
**不可以直接用 `src/feature_cache.py` 的 42 欄快取。** 那份快取含原始 `related_pin_cap_ff`，正是 v4 已修掉的 pin cap 洩漏來源。

**輸入資料**：S1 產生的 `data/cache/plan_v4/<stem>.npy`（特徵）、`<stem>_target.npy`（target）、`<stem>_index.parquet`
（含 `TABLE_KEY`、`slew`、`load`、`family`、`topology_type`、`size`，可以直接餵給 `plan_v4_splits.resolve_split`）。
`<stem>.json` 的 `groups` 記錄欄位分組。

**欄位選擇** `select_columns(groups, manifest)`，必須寫成獨立函式並且有測試：

| experiment | 欄位 |
|---|---|
| 全部共同 | `base_other` + `arc` + `ordinal` |
| E1、E3 | 再加 `pin_cap_own`、`related_pin_cap_missing` |
| E2、E4 | 只再加 `manifest["pin_cap_feature"]`；`pin_cap_feature` 為 `None` 時不加任何 pin cap 欄。**不加** `related_pin_cap_missing`（它由該列自己的 pin cap 算出） |
| 預設不加 | `pvt`、`vt_onehot` |
| `--vt-onehot`（只給 M2-07 消融） | 加入 `vt_onehot`，**同時移除** `vt_ordinal`，兩者不可並存 |

另外要 assert：E2 與 E4 選出的欄位不可以有 `pin_cap_own`；`pin_cap_feature` 為 `None` 時不可有任何 pin_cap 群組欄位。

**CLI 參數**（括號內為預設值）：

- `--cache-dir`（`data/cache/plan_v4`）。快取 stem 不可用 glob 猜，要照 `scripts/plan_v4_preflight.py` 的方式算：
  `features_{dataset_sha[:12]}_{code_hash(FEATURE_CODE)[:12]}`。舊程式留下的快取可能還在同一個資料夾。
  另提供 `--cache-stem` 讓測試可以指定。
- `--manifest`、`--seed`（必填）。`--types`（可選，以 `topology_type` 篩選列；L1 就是一個 type 一次）。
- `--target-transform {zscore,signed_log,shifted_log}`（`zscore`）。
- `--hidden-dims`（`128 128 64`）、`--lr`（`1e-3`）、`--weight-decay`（`1e-5`）、`--micro-batch`（`8192`）、
  `--epochs`（`200`）、`--patience`（`20`）、`--device`（`cuda`）、`--out`（必填）。
- `--select-best {val,last}`（`val`）：`val` 表示最後載回 validation MSE 最低的權重；`last` 表示用最後一個 epoch 的權重（M0-04 用）。
- `--max-train-rows`（不限）：以 `numpy.random.default_rng(seed)` 從 train 列中不放回抽樣，抽到的列號寫進輸出。
- `--vt-onehot`（關）、`--no-test`（M0 階段一律加）。

**流程**：

1. 用 `resolve_split(index, manifest, seed)` 取得 train/validation/test。
2. 用 `--types` 篩選列。
3. 只用 train 列擬合 normalization。std < 1e-12 的欄位（type 內是常數）的 std 設為 1。
4. 做 target transform，規則如下：
   - `zscore`：(y − mean_train) / std_train。
   - `signed_log`：sign(y)·log1p(|y|)，再做 z-score。
   - `shifted_log`：log(y + c)，c = max(0, 1 − min(y_train))，再做 z-score。如果 validation 或 test 有 y + c ≤ 0 的點，就把它截到 1e-6，並記錄截斷的列數。
5. 訓練時把資料整份放上 GPU，每個 epoch 對所有訓練列做一次 `randperm`，損失用 MSE，最佳化器用 AdamW。
6. 依 validation MSE 做 early stopping。
7. 把預測反轉換回 ps，用 `plan_v4_metrics.micro_macro_metrics_v4` 分別計算 **train** 與 **validation** 指標，group 用 `cell_base`。另外單獨報告負 delay 列的 MAE 與列數 `n_negative`（沒有負值列時 MAE 寫 `null`），S10 用 `n_negative` 加權合併 5 個 type。
8. 輸出 `metrics.json`，內容包括 train/validation 指標、`best_epoch`、`epochs_run`、每個 epoch 的平均秒數，以及 `torch.cuda.max_memory_allocated` 的 GPU 峰值 VRAM。
   另外輸出 `config.json`，內容包括所有參數、快取 stem、git commit 與選到的欄位。log 最後一行印出這些數字的摘要。`model.pt` 不進 git。

**測試** `tests/test_plan_v4_train.py`（CPU 可跑，用合成小資料）：

- 欄位選擇表的每一列各一個測試。
- 三種 target transform 的正轉換加反轉換，誤差都小於 1e-6。
- normalization 只用 train 列的統計量：在 validation 列放入極端值，確認 mean 不受影響。
- 跑 `--no-test` 時，test 列的預測從未被計算：用 mock 或計數器確認。

#### S8 補充（2026-12-13）：E2 重訓與小 type 的 validation 保底

兩條規則都是 `EXPERIMENT_PLAN.md` 共用規範在 2026-12-05 鎖定的，M1 的 Ridge／LightGBM 已照做，這次補到 MLP 訓練器。manifests 不變。

**1. E2 重訓（refit）**：E2 一律兩段式訓練。
- 第一段：用 train（2 個 VT）訓練，validation VT 做 early stopping，選出 `best_epoch`。`metrics.json` 的 `train`、`validation` 都是這一段的結果。
- 第二段：把 train 和 validation 合併（3 個 VT），重新估特徵 normalization 和 target transform，用同一個 seed 從頭訓練剛好 `best_epoch` 個 epoch，不做 early stopping。**test 只用第二段的模型評估**，`model.pt` 存的也是第二段的模型。
- 第二段的資訊寫在 `metrics.json` 的 `refit`：`enabled`、`epochs`、`n_rows`、`vt_classes`（應為 3 個 VT）、`train_seconds`、`fit`（3 個 VT 上的擬合指標）、`target_transform`。`config.json` 有 `refit_train_plus_validation`。
- 以下情況會跳過第二段，`refit` 只會寫 `{"enabled": false}`：
  - 加 `--no-test`：調參只看 validation，不需要重訓。
  - 加 `--no-refit`：只給診斷用，**不可以用在論文要報的 E2 結果**。
- E1／E3／E4 不重訓。
- 時間：E2 每個 run 約是原本的 2–2.5 倍，因為要訓練兩次，第二段資料量多約 50%。

**2. 小 type 的 validation 保底**（E1／E3／E4）：
- 在 `--types` 篩選之前，先對整份 index 呼叫 `plan_v4_baselines.apply_type_validation_floor`，和 M1 用的是同一個函式。
- 某個 type 在該 seed 沒抽到任何 validation table 時，從它的訓練 tables 挑一張改成 validation。這種情況只會發生在 `BUFx4f/6f/12f/16f`、`HB1–4`，而且只在部分 seed。挑到的那張表，test 點仍然是 test。
- 被保底的 types 列在 `metrics.json` 的 `validation_floor_types`。
- 以前這些 type 在 L1 會因為 validation 是空的而直接報錯，現在可以跑了。其他 type 的切分完全不變，M0 已有結果不受影響。

**新增測試**（同一個檔案）：
- E2 第二段的列數是 train + validation、epoch 數等於 `best_epoch`。
- 存下來的 normalization 是用 3 個 VT 估的。
- `--no-refit`、`--no-test` 會跳過第二段。
- E1 不重訓。
- 小 type 會被保底，而且它的 test 列數不變。

**桌機冒煙測試**（約幾分鐘）：

```powershell
$log = "F:\nldm-ann-work\logs\S8_refit_smoke.log"
cmd /c "python src/plan_v4_train.py --cache-dir F:\nldm-ann-work\data\cache\plan_v4 --manifest experiments/plan_v4/manifests/E2_LVT.json --seed 11 --types INV --epochs 30 --patience 5 --device cuda --out F:\nldm-ann-work\smoke\E2_LVT_INV_s11 > $log 2>&1"
"exit=$LASTEXITCODE"; Get-Content $log -Tail 5
```

通過條件：
- log 的 `[DONE]` 行出現 `refit=<數字>`，而且這個數字等於 `best_epoch`。
- `metrics.json` 的 `refit.vt_classes` 是 `["RVT","SLVT","SRAM"]`。
- `test.macro.MAE` 有值。

**M0-04 tiny overfit**：

```powershell
$log = "experiments/plan_v4/m0/logs/S8_M0-04.log"
cmd /c "python src/plan_v4_train.py --manifest experiments/plan_v4/manifests/E1_seed11_r50.json --seed 11 --types INV --max-train-rows 2000 --target-transform zscore --hidden-dims 128 128 64 --lr 1e-3 --weight-decay 0 --micro-batch 2000 --epochs 3000 --patience 3000 --select-best last --no-test --device cuda --out experiments/plan_v4/m0/M0-04 > $log 2>&1"
"exit=$LASTEXITCODE"; Get-Content $log -Tail 30
```

- **通過條件**：`metrics.json` 的 train micro R² > 0.999（M0 GO 條件），以最後一個 epoch 的權重計算。報告 GPU 峰值 VRAM 與每個 epoch 的秒數。
- **失敗時**：先檢查 learning rate，以及 normalization 有沒有把常數欄除以 0。仍失敗就回報，不要硬調到過。
- commit：程式、測試、`experiments/plan_v4/m0/M0-04/{metrics.json,config.json}`；tracker 的 M0-04 標為 `DONE`。push。

---

## 第三階段：M0-03 target 變換 pilot（只看 validation）

### S9. 固定 pilot 用的 types，並在訓練前先 commit

規則：從有 3 個以上 size 的 17 個 types 中，**每個 family 取 delay table 最多的 type**；同數時取字母序較前者。
如果 INVBUF 家族選到的不是 BUF，就再加入 BUF，因為 BUF 是已知最難的大 drive 外推。依 `experiments/plan_v4/w1/cell_type_catalog.csv` 算出：

| family | type | 原因 |
|---|---|---|
| INVBUF | INV | 該 family 中 table 最多（264） |
| INVBUF | BUF | 已知最難（大 drive 外推） |
| SIMPLE | XNOR2 | 300，與 XOR2 同數，取字母序較前者 |
| AO | AOI22 | 1,152 |
| OA | OAI22 | 1,152 |

把上表寫成 `experiments/plan_v4/m0/M0-03_plan.json`，內容包含 types、manifest `E1_seed11_r50.json`、seed 11、
三種 transform、固定超參數（`hidden-dims 128 128 64`、`lr 1e-3`、`weight-decay 1e-5`、`epochs 200`、`patience 20`、`micro-batch 8192`），
以及判定規則。**先 commit 並 push 這個檔案，然後才開始訓練。**

判定規則（事先寫死）：

1. 主要指標：每個 transform 的分數是 5 個 type 的 validation macro MAE（ps）的算術平均，最低者勝出。
2. 如果 `(次佳 − 最佳) / 最佳 < 0.02`，改比 5 個 type 的 validation macro P99RE（只算 |y| ≥ 1 ps 的點）的算術平均，低者勝。
3. 負 delay 檢查：把 5 個 type 的 validation 負 delay 列合併算 MAE。如果勝出者的這個值大於 zscore 的 2 倍，就依排名往下換下一個。
   都不符合時就用 `zscore`。validation 中沒有負 delay 列時，跳過這一條，並在 summary 註明。

### S10. 跑 15 個 run（5 types × 3 transforms），每個 type 一個模型（L1）

```powershell
$types = "INV","BUF","XNOR2","AOI22","OAI22"
foreach ($t in $types) { foreach ($tf in "zscore","signed_log","shifted_log") {
  $log = "experiments/plan_v4/m0/logs/S10_${t}_$tf.log"
  cmd /c "python src/plan_v4_train.py --manifest experiments/plan_v4/manifests/E1_seed11_r50.json --seed 11 --types $t --target-transform $tf --hidden-dims 128 128 64 --lr 1e-3 --weight-decay 1e-5 --epochs 200 --patience 20 --micro-batch 8192 --no-test --device cuda --out experiments/plan_v4/m0/M0-03/$t/$tf > $log 2>&1"
  if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 30; throw "M0-03 run failed: $t $tf" }
}}
```

- 接著寫一個彙整表 `experiments/plan_v4/m0/M0-03/summary.md`：每個 type × transform 列出 val macro MAE、P99RE、
  負 delay 列 MAE 與 run 時間，再依 S9 的規則寫出勝出者。
- 鎖定結果：在 `docs/experiment-plan/EXPERIMENT_PLAN.md` 的共用規範加一行「target 變換已鎖定為 X（M0-03，日期）」，
  tracker 的 M0-03 標為 `DONE`。
- commit：`exp(plan-v4): M0-03 target transform pilot (validation only)`，然後 push。

### S11. 停止並回報

做到這裡就停下來，**不要開始 M1。** 回報內容：

1. 每個步驟 PASS/FAIL 的一行摘要。
2. 衝突數、|y| < 1 ps 的佔比。
3. M0-04 的 train R²、VRAM 與每個 epoch 的秒數。
4. M0-03 勝出的 transform 與依據。
5. 實際花的時間。

M1 開始前要和使用者確認的事：L0 的 300–400 張子集、E2 校準 cell 清單，以及 `EXPERIMENT_PLAN.md` 最後一節列出、待和老師討論的統計項目。

---

## 第四階段：S9′–S11′ 重跑 M0-03（2026-12-04 補充）

**已完成 S0–S11 的桌機從這裡開始**。先執行 `git status --short`（必須乾淨）、`git pull origin plan-v4`、`conda activate nldm-v4`。

### 為什麼要重跑

第一次 M0-03（commit `25621c1`）的 15 個 run 中，有 14 個的 `best_epoch` 在 193–200，也就是到第 200 個 epoch 時 validation 誤差都還在下降，模型沒有收斂；另外 1 個（XNOR2 / zscore）在第 148 個 epoch 因 patience 20 提前停止，同樣只經過約 150 次參數更新。
原因是 S10 的設定 `epochs 200` 加 `micro-batch 8192`（手冊撰寫者的錯誤，不是執行者的錯誤）。每個 type 的訓練列只有 4k–26k，
每個 epoch 只更新 1–4 次參數，INV、BUF、XNOR2 總共只更新約 200 次。這樣比到的是「哪個變換在訓練初期收斂得快」，不是最後的準確度。

重跑的理由「14/15 個 run 沒收斂，且全部 run 只有 148–800 次參數更新」可以客觀檢查，跟哪個變換勝出無關。重跑**只改訓練量**，types、manifest、seed、三種 transform、
模型大小、lr、weight decay，以及 S9 的三條判定規則都不變。**不論重跑結果選出哪個變換，都直接採用**，不再依結果調整。

### S9′. 寫重跑計畫並在訓練前 commit

1. 在 `experiments/plan_v4/m0/M0-03/summary.md` 最上方加一段：
   `> **已被取代（2026-12-04）**：本次 15 個 run 中 14 個 best_epoch 在 193–200（另 1 個在 148 提前停止），訓練未收斂（epochs 200 × micro-batch 8192，每個 epoch 僅 1–4 次參數更新）。改以 M0-03r（experiments/plan_v4/m0/M0-03r/）的結果為準。本檔保留作為紀錄。`
   原本的 config/metrics 不要刪、不要移動。
2. 新增 `experiments/plan_v4/m0/M0-03r_plan.json`：先複製 `M0-03_plan.json`，再改以下欄位，其他欄位一律不動。
   - `"run_id": "M0-03r"`
   - `"supersedes": "M0-03 (commit 25621c1)"`
   - `"rerun_reason": "14 of 15 runs had best_epoch in 193-200 of 200 epochs and XNOR2/zscore early-stopped at 148 with patience 20, all with 148-800 parameter updates (not converged); only training budget changes, decision rules unchanged; the rerun winner is adopted regardless of which transform it is"`
   - `hyperparameters` 改為 `epochs 3000`、`patience 150`、`micro_batch 1024`（其他超參數照舊）
   - 新增 `"convergence_rule": "a run is converged only if it early-stopped (epochs_run < 3000), best_epoch >= 1, and best_val_mse_transformed is finite; any non-converged run -> stop and report, do not pick a winner"`
3. tracker 的 M0-03 改為 `READY`（狀態圖例沒有 RERUN），Notes 寫「第一次未收斂（14 個 run 的 best_epoch 在 193–200/200），以 M0-03r 重跑；判定規則不變」。
   `EXPERIMENT_PLAN.md` 中「Target 變換已鎖定為 `shifted_log`」那一行改為「Target 變換：M0-03 第一次未收斂，待 M0-03r 重跑後鎖定」。
4. commit：`exp(plan-v4): lock M0-03r rerun plan (training budget only) before training`，然後 push。**push 完才可以開始 S10′。**

### S10′. 重跑 15 個 run

```powershell
$types = "INV","BUF","XNOR2","AOI22","OAI22"
foreach ($t in $types) { foreach ($tf in "zscore","signed_log","shifted_log") {
  $log = "experiments/plan_v4/m0/logs/S10r_${t}_$tf.log"
  cmd /c "python src/plan_v4_train.py --manifest experiments/plan_v4/manifests/E1_seed11_r50.json --seed 11 --types $t --target-transform $tf --hidden-dims 128 128 64 --lr 1e-3 --weight-decay 1e-5 --epochs 3000 --patience 150 --micro-batch 1024 --no-test --device cuda --out experiments/plan_v4/m0/M0-03r/$t/$tf > $log 2>&1"
  if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 30; throw "M0-03r run failed: $t $tf" }
}}
```

- 預估時間（依第一次 metrics.json 的 sec_per_epoch 換算）：INV/BUF/XNOR2 約 0.025–0.04 秒/epoch，每個 run 最多約 2.5 分鐘；
  AOI22/OAI22 約 0.10–0.15 秒/epoch，每個 run 最多約 8 分鐘。15 個 run 最壞約 1–1.2 小時，early stop 會更快。
- **收斂檢查（先做，再看誤差）**：讀出 15 份 `metrics.json` 的 `epochs_run`、`best_epoch`、`best_val_mse_transformed`。
  每個 run 必須同時符合以下三項才算收斂：
  1. `epochs_run < 3000`：有因 patience 150 提前停止。訓練器在連續 150 個 epoch 沒進步時就停止，
     所以跑滿 3000 代表最後 150 個 epoch 內仍在進步，也就是還沒收斂。
  2. `best_epoch >= 1`。
  3. `best_val_mse_transformed` 是有限數，不是 NaN 或 inf。數值發散時 validation MSE 會變成 NaN，訓練會在第 150 個 epoch 停止，
     這種情況不能當成收斂。
  只要有任何一個 run 不符合，**不要選勝出者**：寫 `experiments/plan_v4/m0/FAILED_S10r.md`，附上 15 個 run 的這三個值。
  只 commit `FAILED_S10r.md` 與 `experiments/plan_v4/m0/logs/S10r_*.log`，**不要** commit `M0-03r/` 資料夾，然後 push 並停止。
- 全部收斂時，寫 `experiments/plan_v4/m0/M0-03r/summary.md`，格式與第一次的 summary 相同，另外加上：
  1. 每個 run 的 `best_epoch`、`epochs_run`，以及收斂檢查結果。
  2. 依 S9 三條規則逐條判定出的勝出者。
  3. 只供參考的對照表：第一次與 M0-03r 各 transform 的 5-type 平均 val macro MAE。**這張表不影響判定。**
- 鎖定：把 `EXPERIMENT_PLAN.md` 那一行改成「Target 變換已鎖定為 X（M0-03r，日期；第一次 M0-03 未收斂已作廢）」，附上數字。
  tracker 的 M0-03 改為 `DONE`，Notes 更新為 M0-03r 的結果。
- commit：`exp(plan-v4): M0-03r target transform rerun (validation only)`，然後 push。

### S11′. 停止並回報

**不要開始 M1。** 回報以下內容：

1. 收斂檢查的結果（15 個 run 的 `best_epoch` / `epochs_run`）。
2. 勝出的 transform 與逐條判定依據，以及和第一次相比結果是否改變。
3. 5 個 type 的 val macro MAE，第一次和重跑各多少。
4. 實際花費的時間。

---

## 第五階段：S12 產生新的 L0 清單（344 張，2026-12-05 補充）

背景：L0 子集改為 86 types × 4 張，每個 type 的 4 張 VT 各 1 張、corner 各至少 1 張、rise/fall 各 2 張（見 `EXPERIMENT_PLAN.md` Block 1）。
抽樣需要完整 parquet，所以在桌機產生。這一步**只**重寫 `experiments/plan_v4/manifests/L0_table_sample.csv` 和
`manifest_index.json` 裡的 `L0_table_sample` 欄位；137 份 manifests 和特徵快取都不會改變。

### S12. 產生並驗證

```powershell
git status --short                 # 必須乾淨
git pull origin plan-v4
conda activate nldm-v4
python -m pytest tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py -q
cmd /c "python scripts/plan_v4_w2.py --only-l0 > experiments/plan_v4/m0/logs/S12_only_l0.log 2>&1"
Get-Content experiments/plan_v4/m0/logs/S12_only_l0.log -Tail 5
python -c "import pandas as pd; l=pd.read_csv('experiments/plan_v4/manifests/L0_table_sample.csv', keep_default_na=False); g=l.groupby(['family','topology_type']); print(len(l), g.ngroups, bool((g.vt_class.nunique()==4).all()), bool((g.corner.nunique()==3).all()), bool(((l.table_type=='cell_rise').groupby([l.family,l.topology_type]).sum()==2).all()), l.corner.value_counts().to_dict())"
cmd /c "python scripts/plan_v4_preflight.py > experiments/plan_v4/m0/logs/S12_preflight.log 2>&1"
Get-Content experiments/plan_v4/m0/logs/S12_preflight.log -Tail 8
git status --short
```

- 載入 parquet 需要約 6–8 GB RAM，先關掉其他大型程式（第一次 S1 曾因記憶體不足失敗）。
- **通過條件**：
  1. pytest 全部通過。
  2. log 結尾有 `[L0] 344 tables`。
  3. 驗證指令印出 `344 86 True True True`，最後的 corner 計數三個值相差不超過 1。
  4. preflight 四項全 PASS。
  5. `git status` 只有 `L0_table_sample.csv`、`manifest_index.json`、`preflight_<主機>.json` 與 S12 log 有變動。
- **失敗時**：照規則 5 寫 `FAILED_S12.md`。不要 commit 新的 L0 清單。
- 通過後 commit：`data(plan-v4): regenerate L0 sample (344 tables, 86 types x 4)`，push 後停止並回報 S12 的 log 結尾與驗證指令的輸出。
