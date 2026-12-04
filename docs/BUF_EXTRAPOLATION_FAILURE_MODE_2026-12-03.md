# BUF 大 drive 外推失敗模式（unseen_cell，舊 42 維特徵 Global ANN）

資料來源：`experiments/asap7_generalization_v1/runs/unseen_cell_seed*/evaluation/per_cell_metrics.csv`，以及 Ridge 的 `experiments/global_ann_ridge_v1/evaluations/`。分析腳本：`scratch/seed23_ann.py`（已執行，輸出已核對）。

## 證據

| 項目 | ANN | Ridge |
|---|---|---|
| BUFx24 在含它的 4 個 seed 的 MAE (ps) | seed 11: 97.8、23: 179.2、37: 48.1、71: 136.9 | 390 / 501 / 455 / 417 |
| BUF 類（15 個 cell/run 觀測）平均 MAE (ps) | 53.3，為各類型最高 | 204.6，為各類型最高 |
| ANN 最差 cell 出現 BUFx24 的 seed 數 | 4 / 5（seed 11 第 3、23 第 1、37 第 1、71 第 1） | 4 / 5 |

- BUFx24 是 BUF 系列中 drive 最大的 cell；它被 hold-out 時，訓練集中沒有同類更大 drive，屬 **drive 軸上的外推**。ANN 與 Ridge 同時在此崩壞，表示不是某個 seed 的訓練問題。
- BUFx24 在 seed 53 沒被選為測試 cell，該 seed 的 macro MAE 最低（15.7 ps），與此一致。
- seed 23 同時含 BUFx24（179 ps）與 BUFx16f（97 ps）兩個大 drive BUF，是其 macro MAE 最高（33.3 ps）的主因之一，但去掉最差 3 個 cell 後仍有 26.1 ps（其他 seed 平均 19.6 ps），因此不是唯一原因。

## 對 v4 計畫的含意

1. E3（leave-one-size-out）要把 **BUF 家族的端點外推 folds** 單獨列出，並與內插 folds 分開報告（計畫已要求，建議加標註 BUF）。
2. 驗證時不要只看 macro MAE，要分類型報告，並列出 max-drive cell 的誤差。
3. `drive_strength` 在訓練範圍外時，ANN 沒有任何保證；conformal 區間（Block 4）的 coverage 在這類 cell 上最可能失效，建議在 Block 4 做 per-drive 的 coverage 分析。

## 未驗證

- 為何外推失敗（特徵尺度、`drive_strength` 與 `related_pin_cap_ff` 的共線性、BUF 的非單調行為）尚未做原因分析，上面只是現象描述。
- `model.pt` 是否可載入與能否重現 `metrics.json`：**已驗證**：重評與 `metrics.json` 逐位元一致，見 `docs/SESSION_HANDOFF_2026-12-03.md` 1.A。
