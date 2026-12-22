# 筆電 session 交接（2026-12-22）

> 給重開 session 的 Claude：先讀本檔，再讀 `docs/experiment-plan/EXPERIMENT_PLAN.md` 開頭（2026-12-17 專班範圍與時程）與 `EXPERIMENT_TRACKER.md`。回覆與文件一律繁體中文。

## 1. 狀態
- 分支 `plan-v4`，已與 origin 同步（HEAD 9750bc4，含桌機 H0 結果）。未追蹤的非我方檔案：`docs/literature/DOWNLOAD_LOG.md`、`reports/`、`research_notes/`。
- M1 基準全部完成（含 M1-05 `ridge_plus_A`、M1-06 `ref_copy`），M2-00 彙總器 `scripts/plan_v4_m2.py aggregate` 完成並有測試。
- **尚無任何 MLP 結果。** 下一個工程步驟是 M2-02（E1）與 M2-05（E2）的 L1 MLP 訓練，在桌機（GTX 1070）跑。

## 2. H0 計時結果（`docs/review/H0_RESULT_agy_2026-12-19.md`）與我的估算
- 4 個 run 全部正常結束，無 OOM、無異常；皆未觸及 epoch 上限。
- 單 type、seed 11：INV 約 22 s、NAND2 約 8 s、最大的 AO333（E2，兩段式 refit）約 113 s，E1 的 AO333 約 879 s（1,452 epochs，0.586 s/epoch）。
- 訓練是單核 CPU 為主（程序約 100% 單核），GPU 使用率約 30–50%，VRAM 峰值不到 200 MiB，顯存不是瓶頸。
- **粗估（未驗證，僅供排程）**：E2 約 0.5 h／fold，4 folds × 5 seeds ≈ 10 h；E1 約 2 h／seed，5 seeds ≈ 10–12 h；合計約 20–40 h。**不需要租 GPU 伺服器**，桌機即可。
- 估算的不確定處：只測了 4 個 run；實際 epoch 數在不同 type、fold 會差很多（E2 的 AO333 在第 4 epoch 就是最佳，E1 則到 1,302）；每個 type 約 4–15 s 的固定開銷 × 86 types 也要算進去。正式跑時以前幾個 fold 的實測校正。
- H0 的分數不得用來做任何決策（只看時間）。

## 3. 已鎖定的決定（不要重新詢問）
- macro R² 唯一口徑；範圍＝ASAP7 跨 VT（E2）必做，sky130、E3、Block 3–5 皆選做或未來工作。
- 專班嚴謹度：不做重統計；核心對手 5 個（L1 MLP、`vt_ratio`、`ridge_log_quad`、Ridge+ 變體 A、`k=1`）；δ=10%、逐 seed refit 已鎖。
- Ridge+ 主變體＝A（使用者 2026-12-19 確認）；B／C 的 test 不得開啟。
- 題目不必保留「取代」。依難度自動調降模型與工作流規模。

## 4. 待辦與待決
1. 桌機：M2-02、M2-05、M2-10（5–8 組小規模 HPO）。啟動前需確認設定與 `--types`／`manifest` 用法，訓練時固定 `OMP/MKL/OPENBLAS_NUM_THREADS=4`。
2. 使用者要做：**查學校口試與論文繳交截止日**；**1 月底與老師談範圍**（要不要 OpenSTA 驗證）與題目措辭。拿到日期後依實際日期重排時程。
3. S13（REF-T2 是否跳過）的判準尚待使用者定，須在看到 M1-07 之前寫成具體門檻。
4. 文獻：驗證報告中 V-L4（期刊應為 Ain Shams）、B8、B9 及 13 項待確認，需筆電端 `reports/` 與 PDF 才能改。
5. 選做：LightGBM＋reference 的 Tier-2 變體（我的建議：主線完成後再說）。
6. 小清理：`summary.md` L6–7 舊文字、`RIDGE_PLUS_MAIN`／jsonl `info.main_variant='C'` 殘留。
7. 使用者問了「論文長什麼樣」，我給了章節骨架；**使用者尚未回覆是否要我先產出第 2、3 章的大綱**。

## 5. 時程摘要（估計，假設每週 15–20 小時；口試目標約 2027-09，可能更早）
| 月份 | A 實驗 | B 文獻／寫作／口試 |
|---|---|---|
| 2026-12 底 | H0 完成（已完成） | 文獻清單、Tang 2025 |
| 2027-01 | M1 收尾、準備 MLP | 文獻精讀；問老師；查截止日 |
| 2027-02 | M2-02／M2-05 | 相關研究章初稿、方法章開始 |
| 2027-03 | M2-10 HPO；**關卡：MLP vs `vt_ratio`** | 方法章定稿 |
| 2027-04 | M5-01 分析出圖 | 結果章骨架、第一批送老師 |
| 2027-05 | 緩衝；M5-02 凍結並打 tag | 寫結果章 |
| 2027-06～08 | 無新實驗 | 結果、討論、結論、定稿送審 |
| 2027-09 | — | 模擬口試、口試 |

## 6. 目前基準數字（E2 primary，macro MAE ps，內插／外插）
`vt_ratio` 3.47／5.84；Ridge+ A 4.18／11.28；`ridge_log_quad` 8.49／13.64；`lgbm` 19.23／21.02；`k=1` 19.23／29.21。E1：`lgbm` 1.21、`lut_linear` 1.98、`ridge_log_quad` 9.66。我對 MLP 的預期（非保證）：E1 約 1–2 ps、E2 內插約 3–8 ps、外插約 10–20 ps，`vt_ratio` 很可能仍最強。
