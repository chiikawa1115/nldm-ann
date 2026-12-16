# 給 agy 的驗證清單：Fable 全面評估後的程式與計畫修訂（2026-12-17）

- 分支：`plan-v4`。受審 commit：`bf8247b`（程式與測試）、`44a0dd5`（EXPERIMENT_PLAN／TRACKER／REVISION 文件）。審查報告本身在 `5679e85`。
- 你的角色：**驗證**。不改 repo 內任何檔案、不 commit。需要寫檔時（重算腳本、暫存輸出）一律寫到 `F:\nldm-ann-work\verify_2026-12-17\`，不要寫進 repo。
- 請逐條回報，不要合併。外部事實請實際開網頁或原始檔，不要憑記憶判定。
- 先前「M2 MLP 會落在 0.8–1.3 ps」的預估沒有根據，請不要引用它當通過標準。
- **不要代使用者做決定**。第六節列出的項目由使用者回答。

## 背景

2026-12-16 用 3 個 Opus（資料消化）加 3 個 Fable（唯讀審查）評估了 E2 實驗設計、程式與指標、論文論述。三份審查報告：

- `docs/review/FABLE_REVIEW_E2_DESIGN_2026-12-16.md`
- `docs/review/FABLE_REVIEW_CODE_METRICS_2026-12-16.md`
- `docs/review/FABLE_REVIEW_THESIS_STATS_LIT_2026-12-16.md`

這些是**審查意見，不是結論**，其中標 `[推測]` 的尚未驗證。審查者在筆電上讀檔，**沒有桌機資料**（`F:` 的特徵快取與 M1 `.npz` 預測檔），所以涉及資料的數字都要你在桌機核對。

2026-12-17 依審查做了以下修改（筆電 `nldm` 環境，`plan_v4` 相關 5 個測試檔 **88 passed**，未在 GPU 與桌機跑過）：

| 項目 | 位置 |
|---|---|
| MLP 每個含 test 的 run 存 `test_pred.npz`（`rows`、`y_true`、`pred_ps`） | `src/plan_v4_train.py` |
| E1 的 `--seed` 必須等於 manifest 的 `split_seed`，否則 `ValueError` | 同上 |
| `stage1_hit_epoch_cap` 旗標與 stderr 警示；`config.json` 加 `manifest_sha256`、`torch_version`、`cuda_device_name` | 同上 |
| M1 summary 新增 `summarize_e2_equal_valvt`（兩個驗證 VT 等權），舊表數字不變 | `scripts/plan_v4_m1.py` |
| 新測試：test 標籤下毒（E1、E2）、npz 重算等於 `metrics.json`、summary 手算驗算 | `tests/test_plan_v4_train.py`、`tests/test_plan_v4_m1.py` |
| 擬定規格 S1–S11、Tracker 同步 | `docs/experiment-plan/` |

## 回報格式

每條一段：

```
[編號] PASS / FAIL / 待確認
證據：<檔案路徑:行號、指令輸出、數字、或網址與你看到的原文>
說明：<FAIL 或待確認時，寫出與主張不符之處，以及你建議的修正>
```

- PASS：你親自看到證據，且符合通過標準。
- FAIL：證據與主張矛盾。
- 待確認：找不到足夠證據，或需要使用者／老師才能回答。請寫明還缺什麼。

最後附總結：FAIL 幾條、待確認幾條，以及你認為最危險的 3 個假設。

---

## 一、程式與測試（桌機 `nldm-v4`，GTX 1070）

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-X1 | `plan_v4` 相關測試全過 | `F:\ana\envs\nldm-v4\python.exe -m pytest -q tests/test_plan_v4_m1.py tests/test_plan_v4_metrics.py tests/test_plan_v4_train.py tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py` | 88 passed（你 12/14 在同環境是 80 passed，新增 8 個） |
| V-X2 | 6 個凍結檔未動 | `tests/test_cached_pipeline.py::test_frozen_sources_and_baseline_untouched` | 1 passed |
| V-X3 | 「test 標籤下毒」測試真的能抓到洩漏（不是永遠會過） | 在 repo **複本**（放 `F:\nldm-ann-work\verify_2026-12-17\repo_copy`）把 `run_training` 的 `train_idx` 改成 `np.concatenate([train_idx, test_idx])`，跑 `tests/test_plan_v4_train.py::test_test_labels_never_reach_training` | 該測試 **FAIL**；複本用完即刪，repo 本體不得改 |
| V-X4 | `test_pred.npz` 足以重算出 `metrics.json` 的 test 指標 | 桌機實跑 `E2_LVT.json`、`--types INV`、seed 11、`--cache-dir F:\nldm-ann-work\data\cache\plan_v4`（同你 12/14 的冒煙指令，輸出到 `F:\...\verify_2026-12-17\E2_LVT_INV_s11`）。再寫腳本：讀 `test_pred.npz` 的 `rows`，用快取 `_index.parquet` 取 `cell_base`，用 `plan_v4_metrics.micro_macro_metrics_v4(floor_ps=NEAR_ZERO_PS)` 重算 | `len(rows) == n_test_rows`；`rows` 無重複且都屬於 `LVT`；重算的 macro MAE、micro MAE 與 `metrics.json` 相對誤差 < 1e-9；`y_true` 等於快取 `_target.npy[rows]` |
| V-X5 | `stage1_hit_epoch_cap` 與實際相符 | 同一指令各跑兩次：(a) 預設預算（200 epochs、patience 20、micro-batch 8192）；(b) M0-03r 預算（`--epochs 3000 --patience 150 --micro-batch 1024`） | 旗標等於 `epochs_run >= epochs`；旗標為 true 時 stderr 出現 `[WARN]`；回報兩組的 `best_epoch`、`epochs_run`、旗標 |
| V-X6 | E1 的 seed 檢查有效，且不會誤傷既有流程 | 用 `E1_seed11_r50.json` 搭 `--seed 23` 與 `--seed 11`；再 grep `docs/` 與 `scripts/` 中所有 `plan_v4_train.py` 指令，確認沒有任何 E1 指令的 `--seed` 與 manifest 的 `split_seed` 不一致 | `--seed 23` 丟出含 `split_seed` 的 `ValueError`；`--seed 11` 正常；列出 grep 找到的每條指令與是否一致（M0-03r、M0-04 等已完成的指令若不一致，請標出） |
| V-X7 | M1 summary 的舊表未變，新增的等權表正確 | **不要覆寫 repo 內的 summary。** 用 `python scripts/plan_v4_m1.py summary --cache-dir F:\nldm-ann-work\data\cache\plan_v4 --pred-root F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1 --out-root F:\nldm-ann-work\verify_2026-12-17\m1_summary`（`--out-root` 需先放一份 `experiments/plan_v4/m1/` 的 jsonl 複本，或依 runbook S6 的方式準備；若無法準備請寫明） | 輸出 `M1 SUMMARY PASS`；`summary.json` 的 `table` 與 repo 內已提交的 `summary.json` 逐列相同；新增 `table_e2_equal_valvt` 與 `table_e2_equal_valvt_per_fold`；抽 3 個方法手算等權值並與表一致 |
| V-X8 | 審查者聲稱「E2 的 `macro_MAE` 是 3:2 加權」成立 | 對 `lgbm` 的 SRAM 折：取兩個驗證 VT 各自的 `macro_MAE`、現行 summary 的值、等權值 | 審查者的數字是 28.13、35.13、現行 30.93、等權 31.63；回報實際值，不吻合就 FAIL 並說明 |
| V-X9 | 新程式沒有改變既有 run 的行為 | 用 12/14 冒煙測試的同一指令（`E2_LVT`、INV、seed 11），比對新舊 `metrics.json` 的 `best_epoch`、`refit.epochs`、`test.macro.MAE` | 與你 12/14 記錄的 19、19、21.4586 ps 相同（CUDA 非逐位元重現，MAE 容許相對誤差 1e-3，超出請回報） |

## 二、審查者的事實主張複核（需桌機資料）

下列數字出自 Fable 報告或其引用的 `RESULTS_PLAN_v4_M1_BASELINES_ANALYSIS_2026-12-11.md`（M1RES）。審查者**沒有核對 `summary.json`**，請回到原始檔案。

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-F1 | 校準 cell 從 4 顆加到每 family 2 顆（共 8 顆），`vt_ratio` 只從 3.47／5.84 降到 3.22／5.25 | `experiments/plan_v4/m1/summary.md` 的 `vt_ratio` 與 `vt_ratio_sens_two_per_family`；**兩者必須取同一 scope**（`common_ratio_sensitivity`） | 在同一 scope 下回報兩組內插／外插數字；若主表 3.4725／5.8365 與 `common_ratio_sensitivity` 的 `vt_ratio` 不同，請寫出兩者各是多少 |
| V-F2 | `ridge_log_quad` 的 E2 逐折 macro MAE：SLVT 8.19、RVT 9.41、SRAM 19.10 | `F:` 的 per-cell 表或 `summary.json` | 逐折回報實際值；特別確認「外插平均 13.64 是被 SRAM 一折拉高」（即 SLVT 低於 RVT） |
| V-F3 | `ridge_log_quad` 的 `primary` 與 `all` scope 在 E2 差 3–4% | `summary.md` 兩個 scope | 回報兩個 scope 的內插／外插值與相對差 |
| V-F4 | `vt_ratio` 的外插 macro P99RE 為 126.9%，`ridge_log_quad` 為 108.0%；SLVT 折 `vt_ratio` 為 219.56% | `summary.md`、M1RES 表 4.2 | 逐項核對 |
| V-F5 | **（推測，請驗證）** `lgbm` 在 E2 結構性失效，行為等同照抄相鄰 VT | 對 `lgbm` 的 E2 測試列，算兩個數：`MAE(預測, 該列真值)` 與 `MAE(預測, 同一格點在「最近的訓練 VT」的真值)` | 只回報兩個數字與「支持／不支持／待確認」，不設門檻；若你有更好的檢驗方式請提出 |
| V-F6 | 24 組 `k_vt` 在 family 之間差異很小，主要隨 corner 與 rise/fall 變動（M1RES 表 4.4） | 若 `k_vt` 有存檔就直接讀；沒有就由 `plan_v4_baselines` 的函式在桌機重算 | 回報 24 組值與「family 間最大差／corner 間最大差」 |
| V-F7 | M1 的 E2 只有 2 個不同結果／折（Ridge、LightGBM），但 summary 以 5 個 seed 計算 SD | `summary.json`、`scripts/plan_v4_m1.py` 的 `share = (name, validation_vt(manifest, seed))` | 回報各 E2 方法每折實際不同結果數 |

## 三、計畫文件一致性

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-D1 | `EXPERIMENT_PLAN.md` 開頭 S3 引用的數字正確：M0-03r 為 `epochs=3000`、`patience=150`、`micro_batch=1024`；M0-03 有 14/15 個 run 的 `best_epoch` 在 193–200 | `experiments/plan_v4/m0/M0-03r/summary.md` L6、`docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` L352 | 逐項相符 |
| V-D2 | S1–S11 彼此、以及與 REVISION §B-2、§B-3、§C-4、§D-1、§H-3 沒有矛盾 | 逐條對照 | 列出每一處矛盾或含糊（特別是 S1 的平均順序、S3 與 REVISION §D-1 第 2 點、S7 與 REVISION §B-2） |
| V-D3 | `PLAN_v4_REVISION_2026-12-11.md` 在 `44a0dd5` 只多一行加註，原文未動 | `git show 44a0dd5 -- docs/PLAN_v4_REVISION_2026-12-11.md` | diff 只有 §D-1 後新增的一段引言 |
| V-D4 | Tracker 中 M1-01～M1-04 的結果數字與 `summary.md` 一致：E1 `lut_linear` 1.9758、`ridge_log_quad` 9.6561、`lgbm` 1.2116；E2 `vt_ratio` 3.4725／5.8365、`ridge_log_quad` 8.4929／13.6442、`lgbm` 19.2347／21.0183；run 數 E1 5／E2 20／E3 380 | `EXPERIMENT_TRACKER.md`、`summary.md` | 逐項相符；`lgbm` 約 14 hr 是否由 HANDOFF 的 S5a/b/c 加總而來 |
| V-D5 | **M2-REF-T2 的設計風險成立**：reference VT 自己的列若當輸入就等於把答案給模型；剔除後第一階段只剩 1 個訓練 VT，`vt_ordinal` 變常數 | 讀 `src/plan_v4_splits.py::validation_vt`、`src/plan_v4_train.py` 與 E2 manifests（`reference_vt`、`heldout_vt`） | 這是邏輯核對。請用 E2_LVT（reference=RVT）與 E2_RVT（reference=LVT）兩種情況，寫出訓練 VT 集合、剔除 reference VT 後各階段剩幾個 VT，並說明審查者的說法是否成立 |
| V-D6 | Tracker M1-06／M1-07／M2-00／M2-REF 的前置與阻塞關係合理 | `EXPERIMENT_TRACKER.md` | 指出任何循環依賴或漏掉的前置 |

## 四、文獻與書目

使用者**尚未讀完** Tang 2025，下面的結論僅作為交叉驗證，不是定案。

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-L1 | Tang 2025 的遷移軸是 timing arc（PRED = 用 source 任務模型對 target 樣本的預測當額外特徵），不是跨 VT | `docs/literature/pdf/reading_list/04_2025_Tang_KnowledgeTransferLibChar.pdf` §3.3.2、Algorithm 1 | 相符；若你讀到任何跨 VT 或 leave-one-VT-out 的設定，判 FAIL 並附頁碼 |
| V-L2 | Tang 2025 的切分是每個 timing arc 內隨機 70/30，沒有留出任何 Vth／VT／process | 同上 §4.1、§3.1 Table 1 | 相符；注意 §4.2.3 的 unseen corner 只內插電壓與溫度（process 固定 SS） |
| V-L3 | Tang 2025 摘要寫「up to 80% and 67%」誤差降幅（45 nm 與 14 nm），而 `README.md` §1.2 表格把「誤差降 67–80%」歸給 GNN-based 方法，疑為誤植 | Tang 摘要原文、`README.md` §1.2 | 確認兩處；說明 README 該列的引用來源是否能找到 |
| V-L4 | 書目錯誤：DL-NLDM（*Alexandria Engineering Journal*）作者應為 Raslan & Ismail 2023，`README.md`（約 L235）與 `docs/LITERATURE_NOTES.md` L3 寫成 Klemme & Amrouch 2022 | 實際開論文頁面（出版社或 DOI） | 回報論文真正的作者、年份、期刊 |
| V-L5 | `FABLE_REVIEW_THESIS_STATS_LIT_2026-12-16.md` §2.5「書目與引述錯誤清單」的其餘項目 | 逐項回原始文獻或原檔 | **逐項**回報 PASS／FAIL／待確認（該清單共約 19 項，編號 B1–B19） |
| V-L6 | Clark 2016 §6：SLVT／LVT／RVT 靠功函數區分，SRAM 另外移除 LDD implant，是結構不同的元件，因此 `vt_ordinal` 等距假設站不住 | `docs/literature/pdf/` 的 Clark ASAP7 PDF（該 PDF 被 `.gitignore` 排除，可能只在筆電；找不到請回報「待確認」並寫明缺什麼） | 回報原文如何描述四種 VT 的差異 |

## 五、請你補充

1. 對 S1–S11，哪些你**不建議採納**？理由。
2. 你認為審查報告中**哪些建議過度**或與已完成的工作衝突（例如與 12/14 你完成的修正衝突）？
3. 你認為計畫中最危險的 3 個假設（這次請特別留意：E2 有效 n=2、`vt_ratio` 很可能贏過 ANN、MLP 與基準的比較口徑）。
4. 現有測試**還缺什麼**？

## 六、需要使用者回答（請勿代答、請勿動工）

- S6 的 δ（「持平」容許差，相對值，提議 10%）。
- S7：refit 的 epoch 數。使用者曾傾向「各驗證 VT 取中位數」，但這與 M1 逐 seed 的做法不一致，**尚未生效**。
- M1-05 Ridge+ 的定義（REVISION §B-4 四個選項，含「不做」）。
- 論文題目措辭、Block 3–5 與 C2 在新範圍下的去留。
- 使用者讀完 Tang 2025 後要回答 4 個問題（PRED 的特徵能否換成參考 VT 的 delay、測試是否有完全沒見過的 Vth、baseline PRR 設定差異、RMSE 與 macro MAE 不可直接比）。

## 七、預備規格（**使用者核准前請勿開工**）

以下是 Tracker 新增項目的預備規格，供你驗證可行性時參考，**不是工作指令**。

- **M1-06（`k=1` 照抄 reference）**：E2，`delay_heldout = delay_ref`，對應鍵與 `vt_ratio` 相同（10 欄格點鍵、9 位小數），scope `primary` 與 `all`，內插／外插分列。CPU、確定性、不需訓練。
- **M1-07（三個 oracle 比值上限）**：E2，用 test 標籤估 `k`：(1) 每個 family×rise/fall×corner 一個；(2) 每張表一個；(3) 每個格點序號一個。**只能當上限參考，不得進主表**。
- **M2-00（MLP 彙總器）**：輸入各 type 的 `test_pred.npz`＋快取 `_index.parquet`；串接成完整測試向量後，以 `Scopes`（`primary`／`all`）與 `micro_macro_metrics_v4` 重算，並輸出 per-cell 表供配對 bootstrap。**不得把 86 份單 type 的 `metrics.json` 平均**（REVISION §C-4）。

## 八、已知未做（不需驗證，僅供知悉）

- NaN R² 與 R²<0 的計數欄。
- `refit_epochs` 與 `validation_vt_override` 覆寫參數。
- `load_context` 拆分、dropout／Huber／排程／Optuna 等 HPO 所需的 CLI。
- M2-00 彙總腳本、M1-06／M1-07 腳本。
- 所有 MLP 的 E2 測試結果（M2 尚未開跑）。
