# PLAN v4 M1 非神經網路基準分析與詳細數值對照報告（2026-12-11）

> **目的**：彙整 Plan v4 M1（`M1-01` LUT、`M1-02` Ridge-log、`M1-03` LightGBM、`M1-04` Ratio Scaling）全量 1,317 runs 的詳細數值，對齊 Git 既有歷史實驗（舊 Global Ridge vs ANN 與 `M0-03r` L1 MLP），並回答核心方法論問題：**「本次線性回歸（`ridge_log_quad` 與 `ridge_log_linear`）是否構成夠強、足以排除 Anti-claim A1（稻草人基準質疑）的對照組？」**
>
> **資料與驗證來源**：
> - M1 正式結果：`plan-v4` @ `8a96c9d`（[summary.md](../experiments/plan_v4/m1/summary.md)、[summary.json](../experiments/plan_v4/m1/summary.json)，`M1 SUMMARY PASS`，1,317 runs 全數由 `.npz` 預測檔重算 MAE 吻合，`clipped_predictions = 0`，`size_ratio` 全部 76 folds `min_size_match_rate = 1.0000`）。
> - M0-03r L1 MLP 驗證參考：`plan-v4` @ `8a74374`（[M0-03r/summary.md](../experiments/plan_v4/m0/M0-03r/summary.md)，5 代表性 types，validation only）。
> - 舊版 Global ANN vs Global Ridge 歷史參考：`af9e137`（[RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md](RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md)）。
> - 執行環境：`DESKTOP-0P2BF8K`（Ryzen 5 2600X、32 GB RAM、GTX 1070 8GB、`F:\ana\envs\nldm-v4\python.exe`）；快取與輸出透過 `--cache-dir` / `--out-root` 導向 `F:\nldm-ann-work\` 執行，零修改任何程式碼、凍結檔或 manifest。

---

## 1. 核心結論：這組線性回歸是否為很好的對照組？

**結論：是，而且非常關鍵——`ridge_log_quad` 與 `ridge_log_linear` 成功堵住了 Anti-claim A1（比較對象過弱之質疑），並與 `LightGBM` / `Ratio Scaling` 形成互補防線。**

1. **相較舊版 Global Raw-Domain Ridge 誤差下降 4～7 倍**：
   - 舊版 42 維全域線性 Ridge 在 random-point / unseen-cell 的 Macro MAE 高達 **`67.82 ps` / `77.12 ps`**（Macro $R^2$ 僅 `0.2802` / **`-0.0359`**，Macro P99RE 超過 `1,000%`），在論文中無法抵禦「線性基準沒做 log 轉換且共用單一全域平面」的質疑。
   - 本次 M1 改採 v4 無衝突特徵、逐 topology type（86 個模型）與 `signed_log` 轉換後，`ridge_log_linear` 在 E1 降至 **`16.80 ps`**（$R^2 = 0.8731$）；加上二次對數交互項（$\log^2 s, \log^2 C, \log s \cdot \log C$ 與所有 arc/VT/corner/drive 特徵之乘積，~146–195 有效欄）的 `ridge_log_quad` 更進一步壓至 **`9.66 ps`**（$R^2 = 0.9492$，甚至**略勝單表 log 軸分段線性內插 `lut_linear_logaxes` 的 `10.01 ps`**）。
2. **在 E2（跨 VT 泛化）反殺 `LightGBM` 超過兩倍，成為無 reference 組真正的守門員**：
   - `LightGBM` 在 E2 內插（LVT / RVT）的 Macro MAE 高達 **`19.23 ps`**（外插 `21.02 ps`），而 **`ridge_log_quad` 僅 `8.49 ps`（外插 `13.64 ps`）**，領先幅度超過 2×。
   - 原因在於 `vt_ordinal` 僅有 4 個離散值 `{0, 1, 2, 3}`，決策樹的階梯分裂無法在相鄰 VT 間做連續線性內插或外推；連續可微的 `ridge_log_quad` 反而成為 M2 神經網路在 E2 必須正面擊敗的最高無 reference 門檻。
3. **在 E3（跨 Size 泛化）呈現「`quad` 強內插、`linear` 穩外插」的互補結構**：
   - 內插（42 folds）：`ridge_log_quad`（**`14.06 ps`**）在 **33 / 42** 個 folds 勝過 `ridge_log_linear`（`16.55 ps`，中位數改善 `-3.98 ps`）。
   - 端點外插（34 folds）：`ridge_log_linear`（**`27.59 ps`**）反而略優於 `ridge_log_quad`（`29.55 ps`），避免高次交互項在少 size（如僅 2 個訓練 size）端點外推發散。同時保留兩者（加上物理公式 `size_ratio` 與 `lgbm`），使對照組在內插與外插都沒有弱點。

---

## 2. 與 Git 既有歷史數值縱向對齊與 M2 MLP 落點推估

### 表 2.1：舊 Global Raw-Domain Ridge vs 新 M1 Per-Type Log-Domain Ridge

| 基準版本 | 粒度 & Target | Random-Point / E1 Macro MAE | Macro $R^2$ | Macro P99RE | Unseen-Cell / E3 Macro MAE | Unseen Macro $R^2$ |
|---|---|---:|---:|---:|---:|---:|
| 舊 Global Ridge（42 維，含 SEQ/transition） | 1 全域模型 + raw ps | `67.82 ps` | `0.2802` | `1069.12%` | `77.12 ps` | `-0.0359` |
| 新 `ridge_log_linear`（v4 無衝突特徵） | 86 types + `signed_log` | `16.8005 ps` | `0.8731` | `76.16%` | `16.5545` / `27.5913 ps` *(內/外插)* | `0.8625` / `0.5528` |
| 新 `ridge_log_quad`（主線性基準） | 86 types + 二次 log 交互項 | **`9.6561 ps`** | **`0.9492`** | **`57.91%`** | **`14.0646`** / `29.5451 ps` *(內/外插)* | `0.8306` / `0.5485` |

### 表 2.2：同 Manifest（`E1_seed11_r50`）、同 5 個代表性 Types 與 `M0-03r` L1 MLP 精確對齊

> Validation 口徑為完全相同的 `E1_seed11_r50` 整表留出 10% validation split（單位：Macro MAE, ps）；右側另附這 5 個 types 在 E1 Test（5-seed 均值、`all` scope）之對照。

| Topology Type | Family | `ridge_log_linear` Val (Test) | `ridge_log_quad` Val (Test) | `lut_linear` Test | `lgbm` Val (Test) | **`M0-03r` L1 MLP (`zscore`) Val** | `M0-03r` (`shifted_log` / `signed_log`) Val |
|---|---|---:|---:|---:|---:|---:|---:|
| `INV` | INVBUF | 22.4969 (21.4937) | 17.2498 (15.6662) | 3.3827 | 2.3549 (1.6003) | **`1.4484`** | 1.3713 / 1.3755 |
| `BUF` | INVBUF | 17.0674 (17.6911) | 10.5359 (10.7837) | 1.3433 | 1.7245 (1.1612) | **`1.4075`** | 0.9231 / 0.7805 |
| `XNOR2` | SIMPLE | 14.9739 (15.8015) | 8.9519 (9.3585) | 1.3652 | 4.0914 (1.9247) | **`3.2911`** | 4.3019 / 4.5357 |
| `AOI22` | AO | 12.8026 (13.1127) | 7.6663 (8.0176) | 2.2995 | 0.9417 (0.6905) | **`0.5539`** | 0.6229 / 0.8828 |
| `OAI22` | OA | 12.8738 (13.2847) | 8.3267 (8.2310) | 2.3307 | 0.8330 (0.6119) | **`0.4936`** | 0.7517 / 0.6537 |
| **5-Type 算術平均** | — | **16.0429 (16.2767)** | **10.5461 (10.4114)** | **2.1443** | **1.9891 (1.1977)** | **`1.4389`** | 1.5942 / 1.6456 |

- **對 M2-02（L1 MLP 於 E1 Test）的數值推估**：
  - E1 的 validation 為整表留出 10%（跨表預測較難），而 E1 的 test 為表內留出 50% 格點（同表存在相鄰訓練點），因此 `lgbm` 由 Val `1.9891 ps` 降至 Test `1.1977 ps`（約 `0.60×`）。
  - `M0-03r` 的 L1 MLP（`zscore`）在 5 個 types 的 Val 上全數勝過 `lgbm`（`1.4389` vs `1.9891 ps`，改善約 `27.7%`）且領先 `ridge_log_quad`（`10.5461 ps`）超過 **7.3 倍**。據此推估 **M2-02 L1 MLP 在全量 E1 Test 的 Macro MAE 將落在 `~0.8–1.3 ps`**，預期大幅擊敗 `ridge_log_quad`（`9.66 ps`）與 `lut_linear`（`1.98 ps`），並與 `lgbm`（`1.21 ps`）正面競爭甚至勝出。

---

## 3. E1（Random-Point Holdout 0.5）完整數值明細與物理剖析

### 表 3.1：E1 全體（`all`）與 L0 抽樣交集（`l0_tables`，344 表）總表（5 seeds）

| Method | Scope | Macro MAE (ps) | SD | Micro MAE (ps) | Macro P90RE (%) | Macro P99RE (%) | Macro $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`lgbm`** | `all` | **1.2116** | 0.0228 | **0.4656** | **3.6309** | **11.1295** | **0.9987** |
| **`lut_linear`** | `all` | **1.9758** | 0.0105 | 1.5907 | 7.9434 | 31.3176 | 0.9938 |
| **`ridge_log_quad`** | `all` | **9.6561** | 0.0418 | 8.6548 | 25.1006 | 57.9113 | 0.9492 |
| `lut_linear_logaxes` | `all` | 10.0147 | 0.0360 | 9.6462 | 26.9277 | 85.2702 | 0.9567 |
| `ridge_log_linear` | `all` | 16.8005 | 0.0360 | 16.4510 | 40.5752 | 76.1628 | 0.8731 |
| **`lgbm`** | `l0_tables` | **1.1652** | 0.0613 | **1.1533** | **3.4437** | **8.4373** | **0.9983** |
| **`lut_linear`** | `l0_tables` | **1.8204** | 0.0429 | 1.7206 | 7.2753 | 20.6427 | 0.9937 |
| **`ridge_log_quad`** | `l0_tables` | **9.1887** | 0.1178 | 9.1014 | 22.5947 | 50.2347 | 0.9489 |
| `lut_linear_logaxes` | `l0_tables` | 9.8459 | 0.1957 | 9.9732 | 27.0875 | 61.9200 | 0.9501 |
| `ridge_log_linear` | `l0_tables` | 16.2777 | 0.1891 | 16.4100 | 38.9358 | 71.5458 | 0.8686 |

### 表 3.2：E1 逐 Seed Macro MAE 明細（`all` scope, ps）

| Method | Seed 11 | Seed 23 | Seed 37 | Seed 53 | Seed 71 | Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| `lgbm` | 1.1992 | 1.1817 | 1.2206 | 1.2424 | 1.2142 | 1.2116 ± 0.0228 |
| `lut_linear` | 1.9693 | 1.9868 | 1.9616 | 1.9770 | 1.9843 | 1.9758 ± 0.0105 |
| `ridge_log_quad` | 9.7119 | 9.6700 | 9.6695 | 9.6195 | 9.6095 | 9.6561 ± 0.0418 |
| `lut_linear_logaxes` | 10.0515 | 10.0197 | 9.9589 | 10.0392 | 10.0041 | 10.0147 ± 0.0360 |
| `ridge_log_linear` | 16.8115 | 16.8315 | 16.8105 | 16.8111 | 16.7381 | 16.8005 ± 0.0360 |

### 表 3.3：E1 分 Family 明細（`all` scope，5-seed 均值：Macro MAE / P99RE / $R^2$）

| Method | AO (42 cells) | OA (34 cells) | INVBUF (37 cells) | SIMPLE (54 cells) |
|---|---|---|---|---|
| **`lgbm`** | **0.6902 ps** / 7.68% / 0.9995 | **0.6864 ps** / 7.38% / 0.9994 | **1.5493 ps** / 11.19% / 0.9978 | **1.7165 ps** / 16.13% / 0.9982 |
| **`lut_linear`** | 1.7763 ps / 25.65% / 0.9954 | 1.8549 ps / 27.66% / 0.9949 | 2.4976 ps / 43.02% / 0.9897 | 1.8495 ps / 30.01% / 0.9948 |
| **`ridge_log_quad`** | 8.3833 ps / 54.33% / 0.9654 | 8.9803 ps / 60.06% / 0.9587 | 9.9981 ps / 48.53% / 0.9333 | 10.8372 ps / 65.77% / 0.9415 |
| `lut_linear_logaxes` | 9.3739 ps / 80.13% / 0.9569 | 9.3032 ps / 82.44% / 0.9573 | 9.3631 ps / 89.58% / 0.9559 | 11.4075 ps / 88.10% / 0.9567 |
| `ridge_log_linear` | 15.4784 ps / 68.72% / 0.8845 | 15.3888 ps / 76.98% / 0.8839 | 16.8589 ps / 66.68% / 0.8551 | 18.6778 ps / 87.94% / 0.8697 |

### 表 3.4：E1 求解器與超參數選擇統計（86 types × 5 seeds = 430 次獨立擬合）

| 模型 | 有效欄數 `n_columns` (min / med / max) | 零空間維度 `null_dims` (min / med / max) | Validation 選定分布 |
|---|---|---|---|
| `ridge_log_quad` | 146 / 171 / 195 | 77 / 107 / 139 | $\alpha$: `1e-2` (167), `1e-3` (140), `1e-8` (43), `1e-4` (37), `1e-5` (14), `1e-1` (14), `1e-6` (13), `1e-7` (2) |
| `ridge_log_linear` | 8 / 15 / 22 | 2 / 3 / 9 | $\alpha$: `1e-8` (306), `1e-2` (64), `1e-3` (38), `1e-1` (17), `1e-4` (5) |
| `lgbm` | 57 維原始特徵 | — | `('raw', 63)`: **212**, `('signed_log', 63)`: **168**, `('raw', 255)`: **36**, `('signed_log', 255)`: **14** |

- **E1 物理剖析**：FinFET delay 近似 $d \approx d_0 + R_{\text{eq}} C_{\text{load}} + \alpha \tau_{\text{slew}}$，在**原始線性軸** $(s, C)$ 上局部接近平面（故 `lut_linear` 達 `1.98 ps`）；但轉至對數空間 $(\log s, \log C)$ 後，因橫跨 64 倍負載範圍以及大 slew × 小 load 的近零／負延遲區（曲率劇變），使得 `lut_linear_logaxes`（`10.01 ps`）與 `ridge_log_quad`（`9.66 ps`）同樣遇到約 9.7–10 ps 的結構上限。此外，Ridge 在 `signed_log` 空間最佳化 MSE，大延遲區微小的對數殘差經 `expm1` 還原回 ps 後會放大誤差。

---

## 4. E2（Leave-One-VT-Out）完整數值明細與「`ridge_log_quad` 反殺 `LightGBM`」剖析

### 表 4.1：E2 全評分口徑總表（含三層資訊分級與校準敏感度）

> 資訊分級：Tier 1 無 reference（`ridge_log_quad` / `ridge_log_linear` / `lgbm`）；Tier 2 有 reference、零校準（待 `M1-05 Ridge+` 填補）；Tier 3 有 reference + 校準 cell（`vt_ratio` 及其 3 組敏感度變體）。

| Method | Scope | Regime | Seeds | Macro MAE (ps) | SD | Micro MAE (ps) | Macro P90RE (%) | Macro P99RE (%) | Macro $R^2$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`vt_ratio`** *(Tier 3)* | `primary` | interpolation | 1 | **3.4725** | — | **3.2690** | **13.5509** | 52.1352 | **0.9937** |
| **`vt_ratio`** *(Tier 3)* | `primary` | extrapolation | 1 | **5.8365** | — | **6.1809** | **21.0087** | 126.9476 | **0.9823** |
| **`ridge_log_quad`** *(Tier 1)* | `primary` | interpolation | 5 | **8.4929** | 0.1448 | **7.8047** | **23.5218** | **45.2613** | **0.9553** |
| **`ridge_log_quad`** *(Tier 1)* | `primary` | extrapolation | 5 | **13.6442** | 0.0057 | **13.1544** | **32.8157** | 108.0104 | **0.9134** |
| `ridge_log_linear` *(Tier 1)* | `primary` | interpolation | 5 | 15.2139 | 0.0101 | 15.1214 | 39.0922 | 63.0841 | 0.8786 |
| `ridge_log_linear` *(Tier 1)* | `primary` | extrapolation | 5 | 19.3107 | 0.0258 | 19.1803 | 45.2442 | 118.2525 | 0.8291 |
| `lgbm` *(Tier 1)* | `primary` | interpolation | 5 | 19.2347 | 0.0009 | 20.9054 | 35.6853 | 76.8961 | 0.8621 |
| `lgbm` *(Tier 1)* | `primary` | extrapolation | 5 | 21.0183 | 1.9189 | 22.6123 | 33.6867 | **98.0619** | 0.8674 |
| `ridge_log_quad` *(167 cells)* | `all` | interp / extrap | 5 | 8.8304 / 14.0694 | 0.1586 / 0.0081 | 7.8237 / 13.1778 | 23.95 / 33.27 | 45.64 / 109.81 | 0.9506 / 0.9076 |
| `lgbm` *(167 cells)* | `all` | interp / extrap | 5 | 19.2283 / 21.0372 | 0.0009 / 1.9398 | 20.8969 / 22.6065 | 35.79 / 33.76 | 77.62 / 99.48 | 0.8628 / 0.8678 |
| `vt_ratio` *(4 cal cells)* | `common_ratio_sens` | interp / extrap | 1 | 3.4977 / 5.8941 | — | 3.2713 / 6.1892 | 13.48 / 20.93 | 51.52 / 126.15 | 0.9937 / 0.9821 |
| `vt_ratio_sens_two_per_family` | `common_ratio_sens` | interp / extrap | 1 | **3.2151 / 5.2544** | — | 2.9792 / 5.2644 | 13.43 / 21.39 | 51.72 / 128.78 | 0.9946 / 0.9850 |
| `vt_ratio_sens_x1_drive` | `common_ratio_sens` | interp / extrap | 1 | 3.7345 / 6.1941 | — | 3.4870 / 6.4733 | 13.33 / 20.40 | 50.32 / 122.78 | 0.9930 / 0.9805 |
| `vt_ratio_sens_single_inv` | `common_ratio_sens` | interp / extrap | 1 | 3.8443 / 5.6607 | — | 4.2250 / 6.2667 | 15.55 / 23.47 | 54.31 / 133.58 | 0.9926 / 0.9820 |

### 表 4.2：E2 逐 VT Fold 完整明細（`primary` scope，5-seed 均值）

| Method | Held-out VT (Regime) | Macro MAE (ps) | Micro MAE (ps) | Macro P90RE (%) | Macro P99RE (%) | Macro $R^2$ |
|---|---|---:|---:|---:|---:|---:|
| **`vt_ratio`** | `LVT` (interp) | **3.0984** | 2.9021 | 14.38% | 67.47% | 0.9936 |
| **`vt_ratio`** | `RVT` (interp) | **3.8466** | 3.6358 | 12.72% | 36.80% | 0.9938 |
| **`vt_ratio`** | `SLVT` (extrap) | **5.1211** | 4.9099 | 28.67% | 219.56% | 0.9758 |
| **`vt_ratio`** | `SRAM` (extrap) | **6.5519** | 7.4520 | 13.35% | 34.33% | 0.9887 |
| **`ridge_log_quad`** | `LVT` (interp) | **7.5733** | 7.1712 | 24.31% | **51.52%** | **0.9579** |
| **`ridge_log_quad`** | `RVT` (interp) | **9.4124** | 8.4381 | 22.73% | **39.01%** | **0.9527** |
| **`ridge_log_quad`** | `SLVT` (extrap) | **8.1901** | 8.2246 | 32.98% | 139.89% | **0.9389** |
| **`ridge_log_quad`** | `SRAM` (extrap) | **19.0982** | 18.0842 | 32.65% | 76.13% | **0.8878** |
| `ridge_log_linear` | `LVT` (interp) | 13.7547 | 13.8084 | 39.31% | 71.18% | 0.8752 |
| `ridge_log_linear` | `RVT` (interp) | 16.6730 | 16.4344 | 38.87% | 54.99% | 0.8820 |
| `ridge_log_linear` | `SLVT` (extrap) | 13.5608 | 13.7305 | 44.84% | 169.05% | 0.8186 |
| `ridge_log_linear` | `SRAM` (extrap) | 25.0606 | 24.6300 | 45.65% | 67.45% | 0.8396 |
| `lgbm` | `LVT` (interp) | 19.2354 | 20.9050 | 41.96% | 104.94% | 0.8306 |
| `lgbm` | `RVT` (interp) | 19.2340 | 20.9057 | 29.41% | 48.85% | 0.8936 |
| `lgbm` | `SLVT` (extrap) | 11.1053 | 11.9630 | 32.34% | 139.22% | 0.9208 |
| `lgbm` | `SRAM` (extrap) | 30.9312 | 33.2616 | 35.03% | 56.90% | 0.8140 |

### 表 4.3：E2 分 Family Macro MAE 明細（`primary` scope, ps）

| Method | Regime | AO | OA | INVBUF | SIMPLE |
|---|---|---:|---:|---:|---:|
| `vt_ratio` | interpolation / extrapolation | 2.876 / 5.056 | 3.227 / 5.653 | 3.075 / 4.657 | 4.357 / 7.356 |
| **`ridge_log_quad`** | interpolation / extrapolation | **7.481 / 12.332** | **8.021 / 13.587** | **8.140 / 11.996** | **9.810 / 15.814** |
| `ridge_log_linear` | interpolation / extrapolation | 14.148 / 17.920 | 13.991 / 18.357 | 14.915 / 17.631 | 17.003 / 22.122 |
| `lgbm` | interpolation / extrapolation | 19.074 / 20.768 | 18.887 / 20.464 | 16.410 / 17.917 | 21.494 / 23.663 |

### 表 4.4：`vt_ratio` 主規格 24 組 `k_vt` 縮放係數表（四個 fold 校準對應率皆 = `1.0`）

| Family | Arc | Corner (FF / TT / SS) | `E2_LVT` (ref RVT) | `E2_RVT` (ref LVT) | `E2_SLVT` (ref RVT) | `E2_SRAM` (ref RVT) |
|---|---|---|---:|---:|---:|---:|
| AO | `cell_fall` | FF / TT / SS | 0.8067 / 0.7989 / 0.7657 | 1.2359 / 1.2516 / 1.3059 | 0.6769 / 0.6653 / 0.6372 | 1.2887 / 1.3504 / 1.4231 |
| AO | `cell_rise` | FF / TT / SS | 0.8387 / 0.8020 / 0.7718 | 1.1923 / 1.2469 / 1.2957 | 0.7367 / 0.6809 / 0.6353 | 1.1671 / 1.2107 / 1.2422 |
| INVBUF | `cell_fall` | FF / TT / SS | 0.8410 / 0.8315 / 0.7979 | 1.1890 / 1.2026 / 1.2533 | 0.7291 / 0.7170 / 0.6815 | 1.2384 / 1.3082 / 1.4049 |
| INVBUF | `cell_rise` | FF / TT / SS | 0.8612 / 0.8314 / 0.7962 | 1.1612 / 1.2028 / 1.2559 | 0.7575 / 0.7200 / 0.6720 | 1.1554 / 1.1950 / 1.2314 |
| OA | `cell_fall` | FF / TT / SS | 0.8121 / 0.7893 / 0.7586 | 1.2314 / 1.2670 / 1.3182 | 0.6958 / 0.6604 / 0.6224 | 1.3033 / 1.3783 / 1.4859 |
| OA | `cell_rise` | FF / TT / SS | 0.8371 / 0.8048 / 0.7903 | 1.1946 / 1.2426 / 1.2653 | 0.7270 / 0.6821 / 0.6590 | 1.1609 / 1.1956 / 1.2312 |
| SIMPLE | `cell_fall` | FF / TT / SS | 0.8063 / 0.7861 / 0.7581 | 1.2376 / 1.2722 / 1.3192 | 0.6759 / 0.6547 / 0.6138 | 1.3021 / 1.3794 / 1.4884 |
| SIMPLE | `cell_rise` | FF / TT / SS | 0.8605 / 0.8325 / 0.7998 | 1.1622 / 1.2012 / 1.2503 | 0.7727 / 0.7280 / 0.6800 | 1.1467 / 1.1899 / 1.2227 |

- **E2 核心機理分析**：
  - `lgbm` 在 `E2_LVT`（`19.2354 ps`）與 `E2_RVT`（`19.2340 ps`）誤差幾乎完全對稱，直接暴露了樹模型在僅有 3 個訓練值（如 `{0, 2, 3}`）的 `vt_ordinal` 上退化為「直接拿鄰近 VT 當作常數葉節點預測」的結構限制；遇到高閾值外插 `SRAM`（`3`）更惡化至 `30.9312 ps`。
  - `ridge_log_quad` 則是連續參數化模型，能沿著 `vt_ordinal` 與 `vt_ordinal × (log_slew, log_load)` 交互項做平滑內外插（LVT `7.57 ps`、RVT `9.41 ps`、SLVT `8.19 ps`、SRAM `19.10 ps`），這讓 **M2 的 L1/L2 MLP 在 E2 擁有真正有挑戰性的無 reference 基準（內插 `8.49 ps` / 外插 `13.64 ps`）**。

---

## 5. E3（Leave-One-Size-Out，17 Types / 76 Folds）完整數值明細與互補分析

### 表 5.1：E3 整體總表（`size_matched` = `all`，全 76 folds `size_match_rate = 1.0000`）

| Method | Regime | Folds | Seeds | Macro MAE (ps) | SD | Micro MAE (ps) | Macro P90RE (%) | Macro P99RE (%) | Macro $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`lgbm`** | interpolation | 42 | 5 | **11.2765** | 0.0963 | 12.8670 | 32.0130 | 56.8954 | **0.9026** |
| **`lgbm`** | extrapolation | 34 | 5 | **22.4239** | 0.4786 | **21.4043** | **57.4802** | **97.4159** | **0.7271** |
| **`size_ratio`** | interpolation | 42 | 1 | **12.8108** | — | **12.0673** | **29.6072** | **44.1371** | 0.8408 |
| **`size_ratio`** | extrapolation | 34 | 1 | **25.4635** | — | 23.1550 | 59.6814 | 106.4068 | 0.6558 |
| `ridge_log_quad` | interpolation | 42 | 5 | 14.0646 | 0.5594 | 14.8107 | 42.2538 | 84.7512 | 0.8306 |
| `ridge_log_quad` | extrapolation | 34 | 5 | 29.5451 | 1.0747 | 24.3615 | 58.1961 | 102.8121 | 0.5485 |
| `ridge_log_linear` | interpolation | 42 | 5 | 16.5545 | 0.4050 | 15.5794 | 51.9242 | 99.4315 | 0.8625 |
| `ridge_log_linear` | extrapolation | 34 | 5 | 27.5913 | 0.8511 | 23.0944 | 56.5991 | 88.5315 | 0.5528 |

### 表 5.2：E3 全部 17 個 Topology Types × 內插／外插 Macro MAE 明細（ps）

| Type | Regime | Folds | `lgbm` | `size_ratio` | `ridge_log_quad` | `ridge_log_linear` |
|---|---|---:|---:|---:|---:|---:|
| `AND2` | interpolation / extrapolation | 1 / 2 | **11.2244** / **24.5978** | 17.4832 / 46.6219 | 18.8209 / 34.7401 | 20.0527 / 30.7978 |
| `AND3` | interpolation / extrapolation | 1 / 2 | 22.9678 / 26.0211 | **6.6281** / **14.9132** | 13.3523 / 21.4310 | 15.0771 / 17.8113 |
| `AOI21` | interpolation / extrapolation | 1 / 2 | 14.8341 / 22.8477 | **4.0746** / **8.1510** | 8.2296 / 13.3455 | 12.1861 / 15.0900 |
| `AOI22` | interpolation / extrapolation | 1 / 2 | 11.7745 / **18.0102** | 11.8235 / 23.6522 | **9.7160** / 18.8797 | 12.7790 / 19.5207 |
| `BUF` | interpolation / extrapolation | 6 / 2 | **8.8148** / **27.0365** | 13.2444 / 37.1165 | 13.2330 / 52.5343 | 16.6333 / 39.9301 |
| `CKINVDC` | interpolation / extrapolation | 8 / 2 | **4.8779** / **4.6876** | 13.0657 / 27.5326 | 7.4925 / 11.6979 | 14.5195 / 11.4469 |
| `INV` | interpolation / extrapolation | 9 / 2 | **8.9319** / **25.0533** | 10.6741 / 36.0927 | 13.6040 / 39.9687 | 18.1450 / 53.6605 |
| `NAND2` | interpolation / extrapolation | 4 / 2 | **11.1157** / 22.1014 | 23.4141 / **14.6669** | 14.4779 / 28.4754 | 15.3389 / 24.0746 |
| `NAND3` | interpolation / extrapolation | 1 / 2 | 17.9146 / 20.7067 | **3.9693** / **12.5170** | 16.6789 / 31.7449 | 15.1758 / 27.9860 |
| `NOR2` | interpolation / extrapolation | 3 / 2 | 14.5174 / 19.5297 | 12.3949 / **17.2676** | **11.1568** / 26.8204 | 17.1124 / 24.5823 |
| `NOR3` | interpolation / extrapolation | 1 / 2 | 19.0672 / 23.3029 | **4.5263** / **14.2734** | 16.2453 / 27.0561 | 15.8489 / 22.9621 |
| `OAI21` | interpolation / extrapolation | 1 / 2 | 11.2925 / 17.5876 | 10.0230 / 20.0506 | **8.3939** / **16.2460** | 11.6220 / 18.3393 |
| `OAI22` | interpolation / extrapolation | 1 / 2 | **9.5047** / **17.9399** | 11.9628 / 23.9309 | 10.3096 / 19.3520 | 13.1696 / 20.4613 |
| `OR2` | interpolation / extrapolation | 1 / 2 | 29.0755 / **21.3447** | 20.6357 / 55.0285 | **10.5213** / 48.3401 | 19.4450 / 64.4034 |
| `OR3` | interpolation / extrapolation | 1 / 2 | 20.7413 / 20.7415 | **6.4714** / **14.5606** | 20.7237 / 34.9884 | 19.0156 / 20.9864 |
| `XNOR2` | interpolation / extrapolation | 1 / 2 | 23.3184 / 32.3891 | **16.1410** / 36.3172 | 60.4995 / 36.9717 | 32.5868 / **29.2013** |
| `XOR2` | interpolation / extrapolation | 1 / 2 | 21.5850 / 37.3083 | **13.4165** / 30.1871 | 44.0649 / 39.6750 | 16.3766 / **27.7983** |

### 表 5.3：E3 中 `ridge_log_quad` 劣於 `ridge_log_linear` 最顯著的前 8 個 Folds

| Held-out Cell (Fold) | Regime | `ridge_log_quad` (ps) | `ridge_log_linear` (ps) | 差值 `quad − linear` (ps) | `quad` 有效欄數 |
|---|---|---:|---:|---:|---:|
| `OR3x4_ASAP7_75t` | extrapolation | 50.1396 | 21.6220 | +28.5177 | 155 |
| `XNOR2x1_ASAP7_75t` | interpolation | 60.4995 | 32.5868 | +27.9127 | 183 |
| `XOR2x1_ASAP7_75t` | interpolation | 44.0649 | 16.3766 | +27.6883 | 183 |
| `BUFx24_ASAP7_75t` | extrapolation | 83.6130 | 59.4479 | +24.1651 | 147 |
| `XOR2x2_ASAP7_75t` | extrapolation | 54.7839 | 36.1289 | +18.6551 | 183 |
| `XNOR2x2_ASAP7_75t` | extrapolation | 47.0889 | 34.7858 | +12.3031 | 183 |
| `BUFx10_ASAP7_75t` | interpolation | 30.9102 | 22.2343 | +8.6759 | 147 |
| `NOR3x2_ASAP7_75t` | extrapolation | 27.0154 | 18.4447 | +8.5707 | 160 |

- **E3 歸因與設計驗證**：
  - 在 42 個內插 folds 中，`ridge_log_quad` 贏下 **33 / 42**（中位數 `-3.98 ps`）；但在 34 個端點外插 folds 中僅贏 **12 / 34**（中位數 `+2.24 ps`）。
  - 原因有二：(1) 特徵 `drive_strength` 為線性輸入（非 $1/\text{size}$ 或 $\log \text{size}$），當某 type 僅 3 種 size（訓練集僅剩 **2 個離散 size 值**）時，`ridge_log_quad` 展開 147–183 維二次交互項去擬合兩點，導致 `OR3x4`、`BUFx24`、`XOR2`、`XNOR2` 出現高次外推發散；(2) E3 validation 依計畫採按表留出 10%（涵蓋所有訓練 sizes，非 leave-one-size-out），因此選出的正則化 $\alpha$ 較偏向表間內插而非抑制跨 size 外推。同時報告 `ridge_log_quad`（主）與 `ridge_log_linear`（附）加上 `size_ratio`（物理 $a + b/\text{size}$）完美呈現了參數化模型在內插與外插間的真實權衡。

---

## 6. 對論文敘事、`M1-05 Ridge+` 與後續 `M2` 實驗的建議

1. **`M1-02`（Ridge-log）無需重跑或修改**：`ridge_log_quad` + `ridge_log_linear` 已達成高說服力且透明的線性基準，直接支撐排除 Anti-claim A1。
2. **向指導教授建議 `M1-05 Ridge+` 採用 LIBMixer log-domain reference residual 定義**：
   - `ridge_log_quad` 本身已具備 ~150–195 維交互項，無須再做無 reference 加特徵版。
   - 在 E2 的三層資訊架構中（Tier 1 無 reference：`ridge_log_quad` `8.49 / 13.64 ps`、`lgbm` `19.23 / 21.02 ps`；Tier 3 有 reference + 4 顆校準 cell：`vt_ratio` `3.47 / 5.84 ps`），目前獨缺 **Tier 2（有 reference table、零新 VT 校準樣本）**；採用 LIBMixer §4.1.3 reference residual 定義將使 Table 2 的三層資訊比較完整對稱。
3. **進入 `M2`（GTX 1070 GPU-resident MLP 主線）的核心驗證目標**：
   - **E1**：驗證 L1 MLP 是否如 `M0-03r` 預示落於 **`~0.8–1.3 ps`**（大幅勝過 `ridge_log_quad` `9.66 ps` 與 `lut_linear` `1.98 ps`，與 `lgbm` `1.21 ps` 匹敵並通過 L0→L1 gate）。
   - **E2**：真正的無 reference 試金石是 **`ridge_log_quad`（內插 `8.49 ps` / 外插 `13.64 ps`）**，而非表現失靈的 `lgbm`（`19.23 / 21.02 ps`）。
   - **E3**：檢驗 L1/L2 MLP 能否在內插（對照 `lgbm` `11.28 ps`、`size_ratio` `12.81 ps`、`ridge_log_quad` `14.06 ps`）與端點外插（對照 `lgbm` `22.42 ps`、`size_ratio` `25.46 ps`）展現更穩定的跨 size 泛化。
