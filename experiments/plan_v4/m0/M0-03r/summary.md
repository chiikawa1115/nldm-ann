# M0-03r Target Transform Rerun Summary（Validation Only）

- **日期**：2026-12-05
- **取代對象**：`M0-03`（commit `25621c1`，第一次因 14/15 run 未收斂已作廢）
- **Manifest**：`experiments/plan_v4/manifests/E1_seed11_r50.json`（seed = 11，`--no-test`，完全未計算 test 指標）
- **固定超參數**：`hidden_dims=[128, 128, 64]`、`lr=1e-3`、`weight_decay=1e-5`、`epochs=3000`、`patience=150`、`micro_batch=1024`、`select_best=val`、`device=cuda`（GTX 1070）
- **總執行時間**：973.92 s（16.23 分鐘，15 runs；單 run 32.56–128.00 s，各 run 內部 `total_seconds` 加總 895.87 s）
- **收斂檢查**：**15 / 15 PASS**（全部 run 皆滿足 `epochs_run < 3000`、`best_epoch >= 1`、`best_val_mse_transformed` 為有限數）
- **鎖定勝出者**：**`zscore`**

---

## 1. 收斂檢查與逐 Type × Transform 結果（Validation）

| Type | Family | Transform | `best_epoch` / `epochs_run` | `best_val_mse_transformed` | Converged | Val Macro MAE (ps) | Val Macro P99RE (%) | Val Neg MAE (ps) | `n_neg` | Run Time (s) |
|---|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| INV | INVBUF | `zscore` | 878 / 1028 | 8.3977e-04 | PASS | 1.4484 | 14.36 | 0.8958 | 1 | 40.57 |
| INV | INVBUF | `signed_log` | 1344 / 1494 | 7.3395e-04 | PASS | 1.3755 | 7.88 | 0.6436 | 1 | 44.09 |
| INV | INVBUF | `shifted_log` | 1227 / 1377 | 3.7709e-04 | PASS | 1.3713 | 5.74 | 0.1768 | 1 | 43.64 |
| BUF | INVBUF | `zscore` | 511 / 661 | 1.3140e-03 | PASS | 1.4075 | 7.88 | — | 0 | 34.11 |
| BUF | INVBUF | `signed_log` | 1869 / 2019 | 2.9146e-04 | PASS | 0.7805 | 3.12 | — | 0 | 49.65 |
| BUF | INVBUF | `shifted_log` | 1175 / 1325 | 4.1366e-04 | PASS | 0.9231 | 3.78 | — | 0 | 44.19 |
| XNOR2 | SIMPLE | `zscore` | 523 / 673 | 7.3050e-03 | PASS | 3.2911 | 28.51 | 7.0525 | 2 | 37.09 |
| XNOR2 | SIMPLE | `signed_log` | 167 / 317 | 1.0424e-02 | PASS | 4.5357 | 37.05 | 4.8942 | 2 | 32.56 |
| XNOR2 | SIMPLE | `shifted_log` | 840 / 990 | 8.5915e-01 | PASS | 4.3019 | 33.38 | 5.3720 | 2 | 41.97 |
| AOI22 | AO | `zscore` | 1799 / 1949 | 1.0668e-04 | PASS | 0.5539 | 10.03 | 1.8106 | 2 | 128.00 |
| AOI22 | AO | `signed_log` | 747 / 897 | 4.5010e-04 | PASS | 0.8828 | 5.63 | 0.7820 | 2 | 73.20 |
| AOI22 | AO | `shifted_log` | 1645 / 1795 | 1.7854e-04 | PASS | 0.6229 | 5.19 | 1.0714 | 2 | 105.48 |
| OAI22 | OA | `zscore` | 1517 / 1667 | 8.0745e-05 | PASS | 0.4936 | 6.57 | 0.7199 | 9 | 100.04 |
| OAI22 | OA | `signed_log` | 702 / 852 | 3.9195e-04 | PASS | 0.6537 | 5.05 | 0.7141 | 9 | 63.49 |
| OAI22 | OA | `shifted_log` | 572 / 722 | 2.5843e-04 | PASS | 0.7517 | 6.95 | 0.4484 | 9 | 57.79 |

---

## 2. 跨 5 Types 彙整與判定規則（依 `M0-03r_plan.json`）

| Transform | 5-Type Mean Val Macro MAE (ps) | 5-Type Mean Val Macro P99RE (%) | Pooled Val Neg MAE (ps, n=14) | 5 Runs 總耗時 (s) |
|---|---:|---:|---:|---:|
| **`zscore`** | **1.4389** | 13.47 | 1.7929 | 339.81 |
| `shifted_log` | 1.5942 | 11.01 | 1.2214 | 293.07 |
| `signed_log` | 1.6456 | 11.75 | 1.3159 | 262.99 |

### 逐條判定

1. **收斂前置檢查**：15 個 run 全數符合 `epochs_run < 3000`（範圍 317–2019）、`best_epoch >= 1`（範圍 167–1869）與 `best_val_mse_transformed` 為有限數，**全數通過**。
2. **主要指標（5-type validation macro MAE 算術平均，低者勝）**：
   - 排名：**`zscore`（1.4389 ps）** < `shifted_log`（1.5942 ps） < `signed_log`（1.6456 ps）。
3. **平手檢查（`(次佳 − 最佳) / 最佳 < 0.02` 時改比 P99RE）**：
   - `(1.594162 − 1.438883) / 1.438883 = 0.107916`（**10.79%** ≥ 2.0%），**未觸發**平手條款，維持 `zscore` 勝出。
4. **負 delay 保護檢查（合併 5 type 共 14 筆 validation 負值列之加權 MAE ≤ 2 × `zscore`）**：
   - `zscore` 合併負 delay MAE = **1.7929 ps**（2 倍上限 = 3.5858 ps）；勝出者即為 `zscore` 本身，**通過**檢查。

### 結論

依事先鎖定的判定規則，Plan v4 target 變換正式鎖定為 **`zscore`**（raw delay 直接以訓練集平均與標準差標準化）。

---

## 3. 參考對照表：第一次 M0-03 vs 重跑 M0-03r（僅供參考，不影響判定）

| Transform | M0-03（未收斂）5-Type Mean Val Macro MAE (ps) | M0-03r（已收斂）5-Type Mean Val Macro MAE (ps) | 差值 (ps) |
|---|---:|---:|---:|
| **`zscore`** | 4.1645 | **1.4389** | -2.7257 |
| `shifted_log` | 3.8540 | 1.5942 | -2.2599 |
| `signed_log` | 3.9929 | 1.6456 | -2.3473 |
