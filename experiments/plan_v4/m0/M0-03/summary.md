> **已被取代（2026-12-04）**：本次 15 個 run 中 14 個 best_epoch 在 193–200（另 1 個在 148 提前停止），訓練未收斂（epochs 200 × micro-batch 8192，每個 epoch 僅 1–4 次參數更新）。改以 M0-03r（experiments/plan_v4/m0/M0-03r/）的結果為準。本檔保留作為紀錄。

# M0-03 Target Transform Pilot Summary（Validation Only）

- **日期**：2026-12-04
- **Manifest**：`experiments/plan_v4/manifests/E1_seed11_r50.json`（seed = 11，`--no-test`，完全未計算 test 指標）
- **固定超參數**：`hidden_dims=[128, 128, 64]`、`lr=1e-3`、`weight_decay=1e-5`、`epochs=200`、`patience=20`、`micro_batch=8192`、`select_best=val`、`device=cuda`（GTX 1070）
- **總執行時間**：479.93 s（15 runs；單 run 25.15–31.71 s）
- **鎖定勝出者**：**`shifted_log`**

---

## 1. 逐 Type × Transform 結果（Validation）

| Type | Family | Transform | Val Macro MAE (ps) | Val Macro P99RE (%) | Val Neg MAE (ps) | `n_neg` | Best / Run Epochs | Run Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| INV | INVBUF | `zscore` | 6.0292 | 64.65 | 7.0621 | 1 | 200 / 200 | 25.75 |
| INV | INVBUF | `signed_log` | 6.6804 | 35.47 | 4.2193 | 1 | 200 / 200 | 25.51 |
| INV | INVBUF | `shifted_log` | 6.6300 | 36.05 | 3.9253 | 1 | 199 / 200 | 25.29 |
| BUF | INVBUF | `zscore` | 3.9982 | 16.97 | — | 0 | 199 / 200 | 25.61 |
| BUF | INVBUF | `signed_log` | 3.5755 | 13.45 | — | 0 | 200 / 200 | 25.85 |
| BUF | INVBUF | `shifted_log` | 3.7335 | 13.81 | — | 0 | 200 / 200 | 25.15 |
| XNOR2 | SIMPLE | `zscore` | 6.7147 | 82.63 | 25.2961 | 2 | 128 / 148 | 25.40 |
| XNOR2 | SIMPLE | `signed_log` | 5.2687 | 39.64 | 13.7963 | 2 | 200 / 200 | 25.37 |
| XNOR2 | SIMPLE | `shifted_log` | 4.9605 | 44.75 | 17.1137 | 2 | 200 / 200 | 25.75 |
| AOI22 | AO | `zscore` | 2.0277 | 31.69 | 2.2763 | 2 | 199 / 200 | 28.71 |
| AOI22 | AO | `signed_log` | 2.2914 | 12.56 | 0.5167 | 2 | 194 / 200 | 29.02 |
| AOI22 | AO | `shifted_log` | 1.9858 | 17.51 | 1.8254 | 2 | 199 / 200 | 29.02 |
| OAI22 | OA | `zscore` | 2.0529 | 35.85 | 3.7800 | 9 | 196 / 200 | 29.45 |
| OAI22 | OA | `signed_log` | 2.1485 | 19.76 | 1.7127 | 9 | 193 / 200 | 31.71 |
| OAI22 | OA | `shifted_log` | 1.9603 | 16.59 | 3.0589 | 9 | 196 / 200 | 29.80 |

---

## 2. 跨 5 Types 彙整與判定規則（依 `M0-03_plan.json`）

| Transform | 5-Type Mean Val Macro MAE (ps) | 5-Type Mean Val Macro P99RE (%) | Pooled Val Neg MAE (ps, n=14) | 5 Runs 總耗時 (s) |
|---|---:|---:|---:|---:|
| **`shifted_log`** | **3.8540** | 25.74 | 4.9524 | 135.01 |
| `signed_log` | 3.9929 | 24.17 | 3.4471 | 137.47 |
| `zscore` | 4.1645 | 46.36 | 6.8734 | 134.92 |

### 逐條判定

1. **主要指標（5-type validation macro MAE 算術平均，低者勝）**：
   - 排名：`shifted_log`（**3.8540 ps**） < `signed_log`（3.9929 ps） < `zscore`（4.1645 ps）。
2. **平手檢查（`(次佳 − 最佳) / 最佳 < 0.02` 時改比 P99RE）**：
   - `(3.992922 − 3.854030) / 3.854030 = 0.036038`（**3.60%** ≥ 2.0%），**未觸發**平手條款，維持 `shifted_log` 勝出。
3. **負 delay 保護檢查（合併 5 type 共 14 筆 validation 負值列之加權 MAE ≤ 2 × `zscore`）**：
   - `zscore` 合併負 delay MAE = 6.8734 ps（2 倍上限 = 13.7467 ps）。
   - `shifted_log` 合併負 delay MAE = **4.9524 ps**（低於 `zscore` 本身，遠低於 2 倍上限），**通過**檢查。

### 結論

依事先鎖定的判定規則，Plan v4 target 變換正式鎖定為 **`shifted_log`**（`log(y + c)` 接 z-score，其中 `c = max(0, 1 - min(y_train))`）。
