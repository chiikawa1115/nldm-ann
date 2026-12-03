# Experiment Tracker：NLDM-ANN v4 階層式合併與 Sign-off 驗證

> **狀態圖例**：`DONE`（已完成並核對）／`READY`（前置條件滿足、可立即啟動）／`BLOCKED`（等待前置 Milestone Gate）／`NICE-TO-HAVE`（選做，不阻塞主線）／`CUT`（已依精實原則刪減）。
>
> **前導已完成紀錄（非 v4 主線模型）**：
> - `PRE-01`（DONE）：Nangate45 Experiment A v2 per-table MLP vs bilinear LUT（負結果，作動機）。
> - `PRE-02`（DONE）：ASAP7 Plan v4 W1 資料查核（86 types、`when`+`related_pin` 消除 95.46% 衝突、6.1 golden 約束遵守率）。
> - `PRE-03`（DONE）：舊 42 維特徵 Global ANN vs Global Ridge 10-run 配對比較（`RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md`，作歷史背景；不作為 v4 主線證據）。

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| M0-01 | M0 (Sanity) | 驗證 `when` + `related_pin` canonical role + `timing_sense` 特徵管線與快取 | Feature pipeline v4 | Full combinational delay (5.98M rows) | Conflict count (=0), cache I/O time, RAM peak | MUST-RUN | READY（程式已完成，待桌機執行） | 程式已實作於 `src/arc_features.py`、`src/plan_v4_features.py`；2026-12-03 起 `scripts/plan_v4_w2.py` 建快取後自動驗證全量衝突數 = 0，非 0 即 FAIL。同時統計 |y| < 1 ps 的列數（近零門檻） |
| M0-02 | M0 (Sanity) | 產出並核對 E1/E2/E3 group-disjoint manifests 與防洩漏測試 | Split & leakage auditor | E1 (0.5), E2 (4 VT), E3 (17 types ≥3 sizes) | Group overlap (=0), pin-cap leakage check, validation disjointness, SHA-256 | MUST-RUN | READY（程式已完成，待桌機重新產生 manifests） | E1–E4 manifests 與 L0 2,000 張抽樣清單已於 W2 產生；2026-12-03 新增 group-level validation，需在桌機重跑 `plan_v4_w2.py` 讓 manifests 記錄 `validation_rule` 與 validation 列數。L0 300–400 張子集與 E2 校準 cell 清單待定 |
| M0-03 | M0 (Sanity) | Target 變換與負值處理鎖定（3–5 代表性 types） | L1 MLP (raw z-score vs signed log vs shifted log) | E1 (holdout 0.5), 1 seed | Val MAE, P99RE, negative-row error (4,280 rows) | MUST-RUN | BLOCKED (M0-01, M0-02) | 選定 1 種即鎖定，不帶入全量矩陣 |
| M0-04 | M0 (Sanity) | Tiny-subset overfit 與目標 GPU 環境 smoke test | L1 MLP (1 small type) | Tiny train subset (1 table / 1 type) | Train R² (>0.999), GPU memory, CUDA/PyTorch check | MUST-RUN | BLOCKED (M0-01) | 同時排除 GTX 1070 / RTX 3060 環境相容風險 |
| M1-01 | M1 (Baselines) | E1 工業界插值基準 | Bilinear LUT | E1 (holdout 0.5), 5 seeds | Macro/Micro MAE, RMSE, P90/P99RE, R² | MUST-RUN | BLOCKED (M0-02) | 僅適用於 E1；亦為 E1 Ridge+ 之 reference |
| M1-02 | M1 (Baselines) | 無 reference 線性 log-domain 基準 | Ridge-log | E1 (0.5), E2 (4 VT), E3 (17 types), 5 seeds | Macro/Micro MAE, P90/P99RE, R² (interp vs extrap) | MUST-RUN | BLOCKED (M0-01, M0-02) | 排除 Anti-claim A1（修正舊實驗 raw-domain Ridge 過弱問題） |
| M1-03 | M1 (Baselines) | 無 reference 最強 tabular 非神經網路基準 | LightGBM (GBDT) | E1 (0.5), E2 (4 VT), E3 (17 types), 5 seeds | Macro/Micro MAE, P90/P99RE, R², train/infer time | MUST-RUN | BLOCKED (M0-01, M0-02) | 排除 Anti-claim A1；須監控 14.7 GiB RAM 峰值 |
| M1-04 | M1 (Baselines) | 有 reference 工業界比例縮放基準 | VT Ratio Scaling (`k_vt × delay_ref`) & Size Scaling | E2 (4 VT), E3 (17 types), 5 seeds | Macro/Micro MAE, P90/P99RE (interp vs extrap) | MUST-RUN | BLOCKED (M0-02) | 明標資訊量不對等。`k_vt` 只由 E2 校準 cell 估計（校準 cell 排除於評分外）；`k_size` 只由同 type 訓練 sizes 擬合 a + b/size。禁止使用 held-out 資料 |
| M1-05 | M1 (Baselines) | 有 reference 殘差基準（LIBMixer §4.1.3） | Ridge+ (log-domain reference residual) | E1 (0.5), E2 (4 VT), E3 (17 types), 5 seeds | Macro/Micro MAE, P90/P99RE, R² | MUST-RUN | BLOCKED (M0-02, M1-01) | 明標資訊量不對等 |
| M2-01 | M2 (Block 1) | L0 單表基準（縮減抽樣版） | L0 per-table MLP | E1 (holdout 0.5), 300–400 stratified tables, 5 seeds | Macro/Micro MAE, P90/P99RE, param count | MUST-RUN | BLOCKED (M0-03, M1) | 僅用於 L0→L1 non-inferiority gate |
| M2-02 | M2 (Block 1) | L1 合併主線（E1） | L1 per-function-type MLP (86 models) | E1 (holdout 0.5), 5 seeds | Macro/Micro MAE, P90/P99RE, R², paired CI vs L0 | MUST-RUN | BLOCKED (M0-03, M1) | 執行 L0→L1 gate（CI 上界 ≤ 1.10） |
| M2-03 | M2 (Block 1) | L2 合併主線與資料不平衡消融（E1） | L2 per-family MLP (4 models: unweighted vs type-equal-weighted) | E1 (holdout 0.5), 5 seeds | Overall & per-family Macro/Micro MAE, P99RE, per-type ratio | MUST-RUN | BLOCKED (M2-02) | 排除 A5；執行 L1→L2 gate 並產出負遷移清單 |
| M2-04 | M2 (Block 1) | L2 容量對照消融（排除 under-parameterization） | L2 capacity-matched MLP (larger hidden width/depth) | E1 (holdout 0.5), 3 seeds | Per-family & worst-10-type MAE vs standard L2/L1 | MUST-RUN | BLOCKED (M2-03) | 排除 Anti-claim A4 |
| M2-05 | M2 (Block 2) | 跨 VT 泛化主線（L1） | L1 MLP (VT ordinal + ref VT pin cap) | E2 (4 VT folds), 5 seeds | Interp (LVT/RVT) vs Extrap (SLVT/SRAM) Macro MAE, P99RE | MUST-RUN | BLOCKED (M2-02) | 對決 M1-02~M1-05 |
| M2-06 | M2 (Block 2) | 跨 VT 泛化主線（L2） | L2 MLP (type-weighted, VT ordinal + ref VT pin cap) | E2 (4 VT folds), 5 seeds | Interp vs Extrap Macro MAE, P99RE, paired CI vs L1 | MUST-RUN | BLOCKED (M2-03) | 搭配 E1 共同判定 L1→L2 gate |
| M2-07 | M2 (Block 2) | E2 VT 編碼負對照消融 | L1/L2 MLP (VT one-hot) | E2 (4 VT folds), 3 seeds | Macro MAE delta vs VT ordinal | MUST-RUN | BLOCKED (M2-05) | 驗證 ordinal VT 編碼之必要性 |
| M2-08 | M2 (Block 2) | E2 Pin Capacitance 洩漏防線消融 | L1/L2 MLP (no pin cap) | E2 (4 VT folds), 3 seeds | Macro MAE delta vs ref-VT pin cap | MUST-RUN | BLOCKED (M2-05) | 排除 Anti-claim A3 |
| M2-09 | M2 (Block 2) | 跨 Size 泛化主線（L1 & L2） | L1 MLP, L2 MLP | E3 (17 types ≥3 sizes: ~42 interp + extrap folds), 5 seeds | Interp vs Extrap Macro MAE, per-type MAE, P99RE | MUST-RUN | BLOCKED (M2-02, M2-03) | 對決 M1-02~M1-05；不納入 2-size types |
| M3-01 | M3 (Block 3) | 亮點 A 基準：量測無約束模型之物理違反率 | Unconstrained MLP (gate-passing level: L1 and/or L2) | E1 (0.5), E2 (4 VT), 5 seeds | Load/Corner/VT/Slew violation rates, rise/fall direction, MAE | MUST-RUN | BLOCKED (M2 Gate) | 排除 Anti-claim A7（確認無約束模型實際違反程度） |
| M3-02 | M3 (Block 3) | 亮點 A 消融：純軟懲罰版本 | Soft-Penalty-Only MLP (load + corner + VT + slew) | E1 (0.5), E2 (4 VT), 5 seeds | Violation rates, nominal MAE delta vs M3-01 | MUST-RUN | BLOCKED (M3-01) | 檢驗是否需要硬性 monotonic 架構 |
| M3-03 | M3 (Block 3) | 亮點 A 主方法：硬約束 + 軟懲罰 | Hard-Monotonic (load + corner ordinal) + VT/slew soft penalty | E1 (0.5), E2 (4 VT), 5 seeds | Load/Corner violation (=0%?), MAE delta (≤+5%?), slew stratified | MUST-RUN | BLOCKED (M3-01) | 檢驗 H3；slew 分 ≤160 ps vs 160→320 ps 報告 |
| M3-04 | M3 (Block 4) | 亮點 B 基準：簡易固定邊界 | Fixed-Margin Heuristic (±k% / ±k·σ on M3-03 nominal) | E1 (0.5), E2 (4 VT), 5 seeds | Empirical coverage, interval width (abs & rel) | MUST-RUN | BLOCKED (M3-03) | 排除「簡易固定邊界就夠用」質疑 |
| M3-05 | M3 (Block 4) | 亮點 B 消融：未校準 Quantile 模型 | Uncalibrated Quantile MLP (monotonic 3-head pinball loss) | E1 (0.5), E2 (4 VT), 5 seeds | Coverage (overall, per-family, FF×small-load), width, violation | MUST-RUN | BLOCKED (M3-03) | 對照 conformal 校準前後差異 |
| M3-06 | M3 (Block 4) | 亮點 B 主方法：Group-Disjoint Split Conformal | Conformal Quantile MLP (table-disjoint E1; VT-disjoint E2) | E1 (0.5), E2 (4 VT), 5 seeds | Coverage (target 99% setup / 99.9% hold ±1%), width, q_low/q_high violation | MUST-RUN | BLOCKED (M3-05) | 檢驗 H4 與排除 A6（table-level） |
| M4-01 | M4 (Block 5) | `.lib` 寫回與 OpenSTA 讀入驗證（golden transition） | `.lib` exporter + OpenSTA smoke | `ibex` (OpenROAD ASAP7), FF & SS corners | Parse errors (=0), max_transition check, CRPR verified | MUST-RUN | BLOCKED (M3-06) | 明文揭露 transition 採用 golden |
| M4-02 | M4 (Block 5) | OpenSTA Path-Level 精度與 Sign-off 漏報／誤報評估 | Golden vs Unconstrained vs Constrained Nominal vs Constrained Early/Late | `ibex` (FF hold + SS setup, CRPR on), 3 seeds | Path slack MAE/RMSE/max, WNS/TNS delta, FN (target 0), FP cost | MUST-RUN | BLOCKED (M4-01) | 排除 A6（path-level）與 A8；產出 Table 6 |
| M4-03 | M4 (Block 5) | 失敗模式剖析與論文圖表一鍵重建 | Error & worst-family analyzer | All Blocks (M1–M4) | Worst-5 cell families / arcs, Table 1–6 & Fig. 1–6 | MUST-RUN | BLOCKED (M4-02) | 確保所有圖表可由腳本重現 |
| M4-04 | M4 (Polish) | 第二顆電路外部穩健性檢查 | Same as M4-02 | `aes` (OpenROAD ASAP7, FF + SS, CRPR on), 1–3 seeds | Same as M4-02 | NICE-TO-HAVE | BLOCKED (M4-02) | 視時間決定是否納入主文或附錄 |
| APP-01 | Appendix | E4 最小化診斷（僅內插） | L2 MLP vs Ridge-log / Corner Scaling | E4 `leave-TT-out` only (1 fold), 3 seeds | Macro MAE, P99RE | NICE-TO-HAVE | BLOCKED (M2-03) | 僅作附錄探索；不跑 FF/SS 外插與 L1 |
| APP-02 | Appendix | E5 Pareto 圖之 L3 參考點 | L3 single combinational MLP (v4 features) | E1 (holdout 0.5), 1 seed | Macro MAE, param count | NICE-TO-HAVE | BLOCKED (M2-03) | 僅作粒度曲線端點參考 |
| CUT-01 | Cut | E4 leave-FF/SS-out、E1 holdout 0.2、E3 2-size types、L0 2000×5、延伸 C、SEQ、GF180 | — | — | — | CUT | CUT | 詳見 `EXPERIMENT_PLAN.md` 刪減說明 |
