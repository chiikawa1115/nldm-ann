# M1 審查修正紀錄（2026-12-05）

兩份審查：`M1_REVIEW_RESULT_agy_2026-12-05.md`（agy，6 項 FAIL）與 `M1_REVIEW_RESULT_claude_subagent_2026-12-05.md`
（獨立 Claude subagent，結論「需修正後 GO」）。以下修正後 `tests/test_plan_v4_m1.py` 13 項全過。仍無任何 M1 結果。

## 已修正

| 來源 | 問題 | 修正 | 位置 |
|---|---|---|---|
| agy #2 | VT Ratio 的 `.npz`、`n_predicted`、`check.mae_finite` 仍含校準 cell 預測 | 記錄前把該變體自己的校準 cell 預測設為 NaN；summary 也檢查存檔中校準 cell 沒有有限值 | `scripts/plan_v4_m1.py::cmd_ratio`、`audit_records` |
| agy #14 | LightGBM 直方圖預設只抽 200,000 列，大 type 依 seed 抽樣 | `bin_construct_sample_cnt` = 2,000,000（最大 type 約 74 萬列，留餘裕），並傳入每個 `lgb.Dataset(params=p)` | `src/plan_v4_baselines.py::LGBM_BASE_PARAMS`、`lgbm_fit_type` |
| agy #16 | `RidgeFit` 對 Z'Z 做 eigh、未截斷零空間 | 分塊 QR 取 R，再對 R 做 SVD（條件數不平方）；奇異值 ≤ 1e-10 × 最大值的方向權重為 0，`null_dims` 記入結果 | `RidgeFit` |
| agy #17、subagent 必改 2 | 中斷續跑：per-cell CSV 先於 jsonl append 會重複；半行 JSON 讓續跑崩潰 | 寫入順序改為：`.npz`、per-run per-cell CSV 皆原子寫入（tmp + rename），最後 append jsonl 並 fsync（jsonl 這行才算完成）；讀取時截掉不完整的最後一行並警告，非最後一行壞掉才報錯；重複 run_id 直接報錯。合併的 `<experiment>_per_cell.csv` 改由 summary 依 jsonl 已完成的 run 重建 | `read_jsonl`、`Recorder`、`merge_per_cell` |
| agy #18、subagent 建議 | summary GO 檢查不足 | 移除 `drop_duplicates`，重複 run_id 列為 FAIL；所有 scope 的 micro/macro MAE、RMSE、P90/P99RE、R² 必須有限；每個方法的必要 scope 必須存在；`.npz` 的 rows 必須等於 manifest 完整 test 列（擋住 `--types` 子集）；每個 scope 的列數與 cell 數須等於重算的遮罩（E2 primary、common、E3 size_matched 一併核對）並重算 micro MAE；列出 clipped > 0 的 run；summary.md 註明 E2 seed 共用與「SUMMARY PASS 不等於 M1 GO（Ridge+ 未做）」 | `audit_records`、`cmd_summary` |
| agy #19、subagent 建議 | 缺關鍵測試 | 新增：E1/E2/E3 各一份 test 標籤 +1000 下毒（LUT、Ridge、LightGBM、size ratio 預測完全不變）；E2 held-out VT 的 `pin_cap_own` 下毒；合成資料刪掉一張 reference 表（E2_RVT primary 與 all 的差 = 缺對應列 + 校準 cell）；共線 RidgeFit（`null_dims` = 2）；jsonl 半行修復與只重跑該 run；summary 攔截重複 run、缺 run、`--types` 子集 | `tests/test_plan_v4_m1.py` |
| subagent 必改 3 | smoke 只跑小 type，無法估時間與記憶體 | smoke 加入 AO333；`[done]` 行印出 `peak_rss`（psutil）；手冊要求回報桌機 RAM、超過 70% 停止、量完時間先回報再繼續 | 手冊 M1-S0、M1-S1、`peak_memory_gb` |
| subagent 建議 | 手冊「約 6 萬張表」錯誤；E2 seed 共用需揭露 | 改為 122,020 張；第 1 節加註論文揭露與以 fold/cell 為配對單位 | 手冊 |

## 使用者決定（2026-12-05）

1. **E3 Size Ratio 改用格點序號對應**（subagent 必改 1）。已用筆電 `asap7_invbuf.parquet` 查證 ASAP7 的 load 軸隨 drive 等比例放大，計畫 Block 2 原文在 ASAP7 不成立。`size_scaling_predict` 以 (arc, VT, corner, slew 第 i 格, load 第 j 格) 對應；新測試以 load 軸隨 size 放大的合成資料驗證端點與中間 size 都能 100% 對應且精確。計畫與 tracker 已同步修訂。
2. **全域 LightGBM 附報先不加**（subagent 建議）。若口試被問 Anti-claim A1，再以單一 seed 補跑。

## 記錄給 M2

- `src/plan_v4_train.py` 目前沒有實作「小 type validation 保底」。M2 的 per-type / per-family 訓練必須呼叫
  `plan_v4_baselines.apply_type_validation_floor`，否則 ANN 與基準的 validation 不同。
