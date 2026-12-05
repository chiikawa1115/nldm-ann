# 審查請求：PLAN v4 M1 基準方法（程式 + 手冊）

**給 agy。** 請在任何 M1 結果產生前驗證以下內容。目前沒有任何 M1 結果；手冊已標示審查通過前不可執行。

## 要審的檔案

1. `docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md`：第 1 節「鎖定規格」是本次新增的決定，第 2 節是桌機步驟
2. `src/plan_v4_baselines.py`：方法本體（LUT、Ridge-log、LightGBM 設定、VT/size ratio、validation 保底、評分）
3. `scripts/plan_v4_m1.py`：執行、評分範圍（scopes）、結果記錄、彙整與 GO 檢查
4. `tests/test_plan_v4_m1.py`：單元測試 + 合成快取的端到端測試

背景規格：`docs/experiment-plan/EXPERIMENT_PLAN.md`（共用規範、Block 1、Block 2）、`experiments/plan_v4/E2_calibration_cells.json`、`src/plan_v4_splits.py`、`src/plan_v4_train.py::select_columns`。

## 請逐項回答（每項給 PASS / FAIL + 理由；FAIL 請附檔名與行號）

### A. 資料洩漏（最重要）
1. 任何方法的訓練、選參（alpha、LightGBM 組態、迭代數）是否碰到 test 列？
2. E2 VT Ratio：校準 cell 的 held-out VT 資料只用於估 k_vt，且這些 cell 是否在每個 scope 都被排除評分？（本次曾發現並修正 `vt_ratio` 被評在 `all` scope 的問題，請確認已無其他漏網）
3. E2 Ridge/LightGBM 的特徵是否只用 reference VT pin cap（沿用 `select_columns`）？
4. E3 Size Ratio 是否只用同 type 的訓練 sizes？
5. LUT 用「該表所有非 test 點（含 validation）」當已知點，是否構成問題？

### B. 是否符合 EXPERIMENT_PLAN 已鎖定規則
6. E2 refit（alpha / best_iteration 由 validation VT 選定後，以 3 個 VT 重訓）實作是否正確？
7. 「小 type validation 保底」的 hash、salt、選表規則是否與計畫逐字一致？
8. k_vt：10 欄對應鍵、9 位小數、只用 delay_ref ≥ 1 ps、family × rise/fall × corner 24 組中位數，是否一致？
9. E2 評分範圍：主表 163 cells × reference 有對應列；無 reference 方法另報 167 × 全部列；敏感度比較在排除所有候選校準 cell 後的共同 cells，是否一致？
10. E1 只跑 r50、E3 只跑 ≥ 3 sizes（應為 17 types / 76 folds）是否正確？

### C. 新增的鎖定決定（請判斷是否合理、是否需要在執行前修改）
11. LUT 改為 Delaunay 分段線性內插 + 平面外插，主規格用原始軸。這樣命名為「LUT」而非「bilinear」是否恰當？
12. Ridge 與 LightGBM 採 per-type（L1 粒度）而非全域單一模型。是否會被質疑「沒有用最強的全域 GBDT」（Anti-claim A1）？若會，建議加什麼附報？
13. Ridge-log 主規格為 `quad`（log 二次項與其他欄位交互作用），`linear` 附報。是否合理？
14. LightGBM 4 組態小網格、lr 0.05、最多 5000 輪、early stop 100：是否足夠強？桌機時間可否接受（手冊 M1-S1 會先量時間）？
15. E2 相同 validation VT 的 seeds 共用一次計算（方法確定性）：統計上是否需要在論文中特別揭露？

### D. 正確性與可重現性
16. `RidgeFit` 以 X'X/n 特徵分解一次解所有 alpha，數值上是否有風險（共線欄位、α = 1e-8）？
17. 結果 append 到 `.jsonl`、中斷後略過已完成 run：是否可能產生重複或半寫入的紀錄？
18. summary 的 GO 檢查（run 數齊全、無非有限值、由存下的預測重算 MAE）是否足以滿足 M1 GO 條件「通過 metric 核對、無 NaN 或洩漏」？
19. 測試是否涵蓋關鍵風險？缺什麼測試？

## 回覆格式

請把結論寫到 `docs/review/M1_REVIEW_RESULT_2026-12-05.md`：先列總結（GO / 需修正後 GO / NO-GO），再逐項 1–19，最後列「必改」與「建議」兩個清單。**不要直接修改程式或手冊。**
