# 論文框架（2026-12-22）

> 狀態：初稿，題目與章節可再調整。結果章只放已有的基準數字，MLP 一律寫「待跑」。
> 頁碼指 PDF 頁碼。標「未精讀」的文獻，引用前需核對原文。
> 除非另註，E2 數字是 `primary`（163 cells）的 macro MAE（ps），寫成「內插／外插」，MAE、P99RE、R² 一律採兩個驗證 VT 等權（EXPERIMENT_PLAN S1），由各方法的 `E2.jsonl` 計算。`summary.md` 主表是 3:2 加權，數字略有不同（例如 Ridge+ A 為 4.18／11.28，`ridge_log_quad` 為 8.49／13.64）。

## 1. 題目候選

| # | 題目 | 說明 |
|---|---|---|
| 1（建議） | 以多層感知器預測標準元件 NLDM 延遲之跨臨界電壓泛化研究：以 ASAP7 為例 | 直接對應 E2；MLP 輸或贏都適用 |
| 2 | 標準元件延遲表之跨臨界電壓預測：類神經網路與參考表方法之比較 | 若結果落在情境 C 或 D，這個較貼切 |
| 3 | 不同資訊條件下之跨臨界電壓標準元件延遲預測：以 ASAP7 為例 | 強調資訊層級，方法色彩較淡 |

三個題目都不用「取代」：本研究的標準答案就是 `.lib` 表值，沒有 SPICE，無法證明比查表更準。

## 2. 一段話主張

> 新增一種 VT 時，通常要重新特性化整套標準元件。本研究問：如果手上只有其他 VT 的 NLDM 表，能把新 VT 的 delay 預測到多準？我們在 ASAP7 的 167 顆組合邏輯元件上，每次把一整個 VT 留出不看，分內插（LVT、RVT）與外插（SLVT、SRAM）評估，並依「推論時多用了什麼資訊」分三層比較 MLP、線性模型與比例法。

**已有證據（可以先寫）**

1. 資訊量與誤差的對照很清楚：最好的無 reference 基準 `ridge_log_quad` 為 8.52／13.64；加上 reference 表的 Ridge+ A 為 4.18／11.32；再加 4 顆校準 cell 的 `vt_ratio` 為 3.47／5.84。各層方法不同，不能把差距全部歸因於資訊。
2. MAE 最低不代表尾端最好：Ridge+ A 的 P99RE（34.8%／88.1%）低於 `vt_ratio`（52.1%／126.9%）。
3. LightGBM 在 E1 最好（1.21 ps），在 E2 內插卻與照抄 reference 幾乎相同（都約 19.23 ps）。驗證報告確認，它在內插折的預測幾乎等於單側相鄰 VT 的表。
4. 外插平均會掩蓋單折差異：`ridge_log_quad` 在 SLVT 是 8.21，在 SRAM 是 19.08。
5. 補上 `when` 與 `related_pin` 後，特徵相同但 delay 不同的列由 5,707,315 列（95.46%）降為 0。

**待 M2 結果（現在不能寫成結論）**

- MLP 在 E2 是否勝過 `ridge_log_quad`、是否追上使用更多資訊的 Ridge+ A 或 `vt_ratio`。
- MLP 在 E1 是否達到 LightGBM 的水準。
- 小規模調參是否有實質改善（門檻 2%）。
- MLP 的誤差是否同樣集中在 SRAM 折。

## 3. 研究問題

- **RQ1（主）**：推論時不使用 reference 表，L1 MLP 對整個未見 VT 的 delay 預測誤差多大？內插與外插各如何？是否優於同層級的 `ridge_log_quad`？
- **RQ2（主）**：多給一份 reference 表，或再加 4 顆校準 cell，誤差能降多少？在與 `vt_ratio` 完全相同的資訊下，MLP（REF-T3）能否再降低誤差？
- **RQ3（輔）**：同一張表只留約一半的點時，MLP 補值的準確度與內插法、樹模型相比如何？（E1）
- **RQ4（分析）**：誤差集中在哪些 VT 折、corner、family 和 type？

## 4. 逐章大綱

狀態：**可寫**＝現有資料足夠；**等結果**＝需要 M2／M5 輸出。

### 第 1 章 緒論

| 節 | 內容 | 可用材料 | 引用 | 狀態 |
|---|---|---|---|---|
| 1.1 背景 | 說明標準元件 delay 為何存成 7×7 表，以及 cell × VT × corner 如何使表數快速增加。本研究範圍有 122,020 張 delay 表。 | `experiments/plan_v4/w1/cell_type_catalog_summary.json` | ASAP7；Trihy 2008（未精讀） | 可寫 |
| 1.2 動機 | 新增 VT 時已有其他 VT 的表，問能否少做或不做特性化。交代前期 Nangate45 結果：表已存在時，單表 MLP 不如內插，所以轉向「表不存在」的情境。 | `docs/簡報包_20261115_給ClaudeWeb.md`、`docs/M0_BASELINE_AUDIT.md` | Raslan 2023；Klemme 2020 | 可寫 |
| 1.3 研究問題與範圍 | 列 RQ1–RQ4。明說只做組合邏輯的 delay，不做 transition、constraint、power 或 STA 驗證。 | 本檔第 3 節 | — | 可寫 |
| 1.4 貢獻 | 寫評估協定、資訊層級比較，以及 MLP 的適用範圍。 | — | — | 等結果 |

### 第 2 章 背景與相關研究

| 節 | 內容 | 可用材料 | 引用 | 狀態 |
|---|---|---|---|---|
| 2.1 NLDM 與特性化 | 解釋 slew、load、timing arc、`when`、PVT corner。提及 NLDM 之外還有 CCS。 | `docs/PLAN_v4_HIERARCHICAL_MERGE_SIGNOFF.md` | Bai 2024；El Motassadeq 2011、Trihy 2008（未精讀） | 可寫 |
| 2.2 ASAP7 的四種 VT | 說明低漏電主要靠功函數，SRAM 還移除了 LDD。列出 Idsat、Vtsat，指出 SRAM 不只是「再高一階的 VT」。 | — | ASAP7 p.8 §6.1、p.9 表 3–4 | 可寫 |
| 2.3 相關研究分類 | 依第 5 節的四類整理。 | 本檔第 5 節 | 8 篇精讀論文 | 可寫 |
| 2.4 研究缺口 | 放比較表並收斂到一句缺口：精讀的論文都沒有以「留出整個 VT 類別」作為系統性的評估切分。同時交代 Klemme 2020 訓練格點缺 0.7 V、準確度下降的附帶觀察。數字不與本研究並列，因為製程、切法、指標、資訊層級至少有兩項不同。 | 本檔第 5 節 | 同上 | 可寫 |

### 第 3 章 資料與方法

| 節 | 內容 | 可用材料 | 引用 | 狀態 |
|---|---|---|---|---|
| 3.1 資料集 | 167 cells、86 個 function type、4 個 family、4 VT、3 corners、5,978,980 列。說明 P/V/T 共線，因此不主張任何單獨的溫度或電壓效應。 | `experiments/plan_v4/w1/`、`docs/PLAN_v4_REVISION_2026-12-11.md` §A-1 | ASAP7 | 可寫 |
| 3.2 特徵與衝突消除 | 說明 arc 特徵如何消除 95.46% 衝突。E2 的 pin cap 只用 reference VT 的值，避免洩漏。VT 以序號 0–3 編碼，這是等距假設。 | `experiments/plan_v4/w1/conflict_report.json`、`src/plan_v4_features.py` | — | 可寫 |
| 3.3 L1 MLP | 每個 function type 一個 MLP：128-128-64、ReLU、AdamW、MSE、目標 z-score。E2 每個模型 32,129 個參數。說明為何依 type 分群。 | `src/plan_v4_train.py`、`src/models/mlp_nldm.py`、`experiments/plan_v4/m0/M0-03r/summary.md` | Aadam（每 cell 一個模型的前例） | 可寫；調參後設定等結果 |
| 3.4 線性基準 | `ridge_log_quad`：signed-log 目標加二次與交互特徵，推論不用 reference。它與 Klemme 的 PRR 同為多項式 ridge，但粒度、輸入、切法不同，不稱重現。 | `src/plan_v4_baselines.py`、`docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md` | Klemme 2020 p.4；Hoerl 1970（未精讀） | 可寫 |
| 3.5 有 reference 的方法 | 寫 k=1、Ridge+ 變體 A、`vt_ratio`，以及 REF-T3（以 `vt_ratio` 為基底、MLP 學殘差；規格見 EXPERIMENT_PLAN S12，程式待寫）。Ridge+ 要註明「依 LIBMixer 改編」並附差異表，說明變體是用四折合併的驗證結果選出。 | `docs/experiment-plan/RIDGEPLUS_SPEC.md` §3–4、`experiments/plan_v4/E2_calibration_cells.json` | LIBMixer p.4 §4.1.3 與投影片 p.11 | 可寫 |
| 3.6 其他基準 | LightGBM（E1、E2）與 `lut_linear`（E1）。後者是散點三角剖分內插，不是標準 bilinear。 | M1 手冊 | Ke 2017（未精讀） | 可寫 |

### 第 4 章 實驗設計

| 節 | 內容 | 可用材料 | 引用 | 狀態 |
|---|---|---|---|---|
| 4.1 E2 切分 | 留一個 VT、四折；LVT、RVT 為內插，SLVT、SRAM 為外插。說明驗證 VT 輪替，以及選好 epoch 後用三個 VT 重訓。 | `src/plan_v4_splits.py`、EXPERIMENT_PLAN 共用規範 | 對照 Klemme 2021 p.4、p.8 與 Ma 2023 p.4 的切法 | 可寫 |
| 4.2 E1 切分 | 每張表遮住約 50% 的點；驗證集為整張表。 | 同上 | 對照 Raslan 2023、Tang 2025 p.4 | 可寫 |
| 4.3 資訊層級 | Tier 1 推論時不用 reference 表；Tier 2 有 reference、零校準；Tier 3 再加 4 顆校準 cell。說明 Tier 1 仍使用 reference VT 的 pin cap，且同 cell 的其他 VT 在訓練集內。 | EXPERIMENT_PLAN S4 | Bai 2024 p.6（資料量對照） | 可寫 |
| 4.4 指標 | cell 等權 macro MAE 為主，附 P90/P99RE（只算 \|y\| ≥ 1 ps）與 macro R²。解釋兩個驗證 VT 等權，以及 SD 的意義。 | `src/plan_v4_metrics.py`、S1、S2 | — | 可寫 |
| 4.5 調參與防洩漏 | 每個外層折各自選參、2% 門檻、test 不參與。揭露各方法的調參組數不同。 | `docs/experiment-plan/NEXT_STEPS_2026-12-22.md` §3 | — | 可寫 |
| 4.6 環境與重現 | GTX 1070、固定 5 seeds、manifest 雜湊、commit。 | H0 結果、`config.json` | — | 可寫；總時間等結果 |

### 第 5 章 結果

| 節 | 內容 | 可用材料 | 狀態 |
|---|---|---|---|
| 5.1 E1 補值 | 先確認 MLP 在熟悉條件下學得起來，再談泛化。 | `summary.md`；表 5-1 | 基準可寫；MLP 等結果 |
| 5.2 E2 主結果 | 依 Tier 分欄，內插與外插分開，接著列四折。 | 表 5-2、5-3 | 基準可寫；MLP 等結果 |
| 5.3 資訊量的價值 | 由 Tier 1 到 Tier 3 比較誤差與尾端。附校準組敏感度：每 family 2 顆時 3.22／5.25，主規格在同一評分範圍為 3.50／5.89。 | `summary.md` | 基準可寫；MLP 等結果 |
| 5.4 調參前後 | 預設與調參後並列，列出每折選到的設定。 | M2-10 | 等結果 |
| 5.5 誤差拆解 | 依 family、corner、VT 折、最差 10 個 type 拆解；SRAM 折再分 rise/fall（事後描述）。 | M5-01 | 等結果 |

**表 5-1 E1（`all`，5 seeds）**

| 方法 | macro MAE (ps) | P99RE (%) | macro R² |
|---|---:|---:|---:|
| LightGBM | 1.21 | 11.1 | 0.9987 |
| `lut_linear` | 1.98 | 31.3 | 0.9938 |
| `ridge_log_quad` | 9.66 | 57.9 | 0.9492 |
| L1 MLP | 待跑 | 待跑 | 待跑 |

**表 5-2 E2（`primary`，內插／外插）**

| Tier | 方法 | 目標 VT 所需資料 | macro MAE (ps) | P99RE (%) | macro R² |
|---|---|---|---:|---:|---:|
| 1 | **L1 MLP（預設）** | 無 | 待跑 | 待跑 | 待跑 |
| 1 | **L1 MLP（調參後）** | 無 | 待跑 | 待跑 | 待跑 |
| 1 | `ridge_log_quad` | 無 | 8.52／13.64 | 45.3／107.8 | 0.955／0.913 |
| 1 | LightGBM（補充） | 無 | 19.23／21.37 | 76.9／99.2 | 0.862／0.861 |
| 2 | k=1 照抄 reference | 無 | 19.23／29.21 | 77.6／203.2 | 0.862／0.640 |
| 2 | Ridge+ A（改編） | 無 | 4.18／11.32 | 34.8／88.1 | 0.991／0.950 |
| 3 | `vt_ratio` | 4 顆 cell | 3.47／5.84 | 52.1／126.9 | 0.994／0.982 |
| 3 | **REF-T3 MLP** | 4 顆 cell | 待跑 | 待跑 | 待跑 |

**表 5-3 E2 四折 macro MAE（ps，`primary`，驗證 VT 等權）**

| 方法 | LVT（內插） | RVT（內插） | SLVT（外插） | SRAM（外插） |
|---|---:|---:|---:|---:|
| L1 MLP | 待跑 | 待跑 | 待跑 | 待跑 |
| `ridge_log_quad` | 7.58 | 9.46 | 8.21 | 19.08 |
| LightGBM（補充） | 19.24 | 19.23 | 11.11 | 31.63 |
| k=1 | 19.23 | 19.23 | 30.30 | 28.12 |
| Ridge+ A | 4.38 | 3.99 | 6.53 | 16.12 |
| `vt_ratio` | 3.10 | 3.85 | 5.12 | 6.55 |
| REF-T3 MLP | 待跑 | 待跑 | 待跑 | 待跑 |

表 5-2、5-3 的三個指標同一口徑，MLP 也照此計算。`plan_v4_m1.py summary` 的等權表只輸出 macro MAE，P99RE 與 macro R² 需要在 M5-01 新增一小段程式正式產生；上表基準值是依同一公式從既有 `E2.jsonl` 算出，定稿時再核對一次。`vt_ratio` 與 k=1 不分 seed，兩種加權結果相同。

### 第 6 章 討論

| 節 | 內容 | 引用 | 狀態 |
|---|---|---|---|
| 6.1 MLP 何時有用 | 依情境 A–D 選用事先寫好的說法。若輸給 ridge，可提 Tang 的 PRR 整體優於 FFNN，但註明資料規模不同。 | Tang 2025 p.5 圖 4 | 等結果 |
| 6.2 為何比例法強 | 可能原因是同一 VT 內各 cell 的縮放倍率相近，少量校準就能抓到主要變化（這是解讀，需用 k 值表與誤差拆解支持）。同時指出它的尾端誤差較大。 | M1 分析表 4.4 | 可先寫草稿 |
| 6.3 SRAM 折 | 提出假說：LDD 移除、N/P 的 Vth 增量不同。限定指標：SRAM 的 MAE 較高，但 `vt_ratio` 的 P90RE 在 SRAM 是 13.3%，在 SLVT 是 28.7%。 | ASAP7 p.8–9 | 可先寫草稿 |
| 6.4 樹模型為何失效 | VT 只有 4 個離散值，樹的切分無法產生中間值。 | `docs/review/FABLE_REVIEW_VERIFY_RESULT_agy_2026-12-18.md` | 可寫 |
| 6.5 限制 | 只有一套預測性製程、4 個離散 VT、3 個共線 corner；標準答案是 `.lib`；未做 STA；內層驗證多為外插；86 個模型的維護成本。 | ASAP7 p.2；Ma 2023 p.2 | 可寫 |

### 第 7 章 結論與未來工作

| 節 | 內容 | 引用 | 狀態 |
|---|---|---|---|
| 7.1 結論 | 逐一回答 RQ1–RQ4。 | — | 等結果 |
| 7.2 未來工作 | 只有 reference、零校準的 MLP（REF-T2，若未做）、連續 Vth 或功函數輸入、不確定度選校準 cell、跨 size、sky130、物理約束、信賴區間、OpenSTA 驗證。 | Bai 2024；Klemme 2021；Ma 2023 | 可寫 |

**附錄**：Ridge+ 與 LIBMixer 差異表；24 組 k 值；校準敏感度；E3 跨 size 基準（只有基準，沒有 MLP）；調參組數對照；Nangate45 前期結果。

## 5. 相關研究分類與比較表

**分類**

1. **在 slew–load 平面上以網路近似查表**：Raslan 2023。最接近 E1。
2. **以參數化條件產生 library**：Klemme 2020、Klemme 2021、Aadam、Ma 2023。輸入含電壓、Vth 或製程參數，但都沒有以「留出整段條件」作為系統性的評估切分。Klemme 2020 的訓練格點缺 0.7 V，並觀察到該處準確度下降（p.5–6），但這是附帶觀察，而且是連續電壓，不是 VT 類別。
3. **使用既有 library 或模型**：LIBMixer（reference 殘差）、Tang 2025（arc 之間遷移）。最接近 Tier 2 與 Tier 3 的想法。
4. **減少特性化模擬量**：Bai 2024（主動學習）、Tang 2025。

補充候選（皆**未精讀**，引用前需核對）：Hyun 2024（library timing 內插）、Kim 2021（跨 corner delay）、Cheng 2024（統計時序 GNN）、Huang 與 Guan 2024（PVT 下的切換波形）、Jacinto 2023（cell 特性預測）、Amuru 2024（PVT 遷移學習）、Rapp 2022 與 Huang 2021（綜述）。不必全放，挑 2–4 篇核對後引用即可。

**比較表**

| 論文 | 製程／資料 | 輸入 | 切法 | 跨條件 | 對手 | 指標 | 主要結果 | 與本研究相關的缺口 |
|---|---|---|---|---|---|---|---|---|
| LIBMixer（Lee 2025） | ASAP7，198 cells，自行特性化；1,025 組 PVT（p.3–4，表 2–3） | 目標 PVT＋一份 reference library（p.3 圖 2） | PVT 組合 800/180/45（p.4 §4.1.2） | 功函數、V、T；同一功函數的其他 V/T 組合仍在可用資料中（p.4 表 3） | Ridge、Ridge+（p.4 §4.1.3） | MAE、MAPE、SE、R² | Timing MAPE：Ridge 1.77%、Ridge+ 0.24%、LIBMixer 0.11%（p.5 表 5） | 沒有留出整個 VT，也未分內插與外插；Ridge+ 沒有公式 |
| Raslan 2023 | 製程節點未說明；NOR、NAND、INV，SPICE（p.3） | slew、load（p.4） | 原文未說明 | 無 | 7×7、25×25、100×100 查表（p.4 §4.2） | 平均／最大百分比誤差 | delay 平均誤差六列皆優於 7×7，皆輸 25×25 與 100×100（p.5 表 2–4） | 沒有泛化測試；切分不明 |
| Klemme 2020 | 14 nm NC-FinFET，31 cells，482 份可用庫（p.3–4） | 3 個鐵電參數＋V_DD（p.3 表 1） | 以庫為單位 90/10，5 折 CV（p.3 §3.1.1） | 連續參數；訓練格點跳過 0.7 V（p.5–6） | 無其他 ML 對照 | R²；路徑延遲誤差 | 時序 R² 97.00%、電容 99.02%（p.5 §4.1） | 無離散 VT；0.7 V 缺格的準確度下降只是附帶觀察，不是系統性的留出評估 |
| Klemme 2021 | 14 nm FinFET，65 cells，530 份有效庫（p.6） | Vdd、ΔVth −30～80 mV（p.6） | 以庫為單位保留 10%（53 份）（p.4、p.8） | 密集連續 ΔVth；承認缺資料區未正確外插（p.7 圖 6） | 商用流程（p.10 表 II） | R²；路徑延遲與功耗誤差 | 共 2,765 個估計器，其中 2,575 個（93.1%）R² > 99.8%（p.7 圖 5 圖內標註）；離群值約 95%，與循序元件的 setup/hold 和最小脈寬有關（同圖圖說） | ΔVth 是連續偏移，不是 VT 類別；無系統性外插 |
| Tang 2025 | 45 nm 與 14 nm，各 48 cells、48 corners（p.2–4） | PVT、slew、load；PRED 另加來源模型預測（p.3） | 每條 arc 隨機 30% 測試（p.4 §4.1） | arc→arc；另測 30 個未見 corner，只換 V 與 T（p.6 §4.2.3） | SVR、RF、FFNN、PRR（p.3 表 2） | RMSE（各輸出相加，p.4 式 3） | 45 nm 10.4→1.9 ps；14 nm 2.6→0.8 ps（p.6 表 4） | 沒有未見 VT；需要目標 arc 標籤；無簡單縮放基準 |
| Aadam（Ebrahimipour 2020） | 45 nm，HSPICE 老化模擬（p.5 §4.1） | 溫度、應力、slew／load 上下限、W/L、初始 Vth、時間，共 9 個（p.4–5） | 每 cell 隨機 1,000 訓練、600 驗證（p.5 §4.1） | Vth 是輸入，但沒有留出某段 Vth | 散點 LUT、SVM（p.6 §4.3） | RMSPE（分母為預測值，p.6 式 7） | Aadam 0.18–0.34、SVM 0.87–1.37、LUT 3.56–4.95（p.6 表 2） | 驗證集又稱測試集；LUT 不是 7×7 NLDM |
| Ma 2023（arXiv） | 45 nm 與碳奈米管製程，33 cells（p.2–3） | 電晶體圖＋VDD、溫度、連續 Vth、slew、load（p.3 表 II） | 125 個訓練 corner、512 個測試 corner（p.4 §III-A） | 測試點依圖 3 目測在訓練範圍內；外插列為未來工作（p.4、p.6） | Aadam、Klemme 2020 的文獻數字（p.4） | MAPE、RMSPE、R² | delay MAPE 0.47%／0.62%（p.4 表 III） | 無外插、無整個 VT 類別留出、無同資料的 MLP 對照 |
| Bai 2024（MLCAD） | TSMC 22 nm，57 cells、9 corners（p.4–5） | corner、V、T、驅動強度、arc、slew、load（p.2–3） | 主動學習逐輪加樣本（p.5–6）；測試是否排除訓練樣本未說明 | 多 corner 共用模型，未報告留出測試 | Ridge、CSM-NN（p.5 表 2） | MAE、MAPE、模擬次數 | delay 2.05 ps；平均用 27% 模擬次數（p.5 表 2、p.6 表 3） | 無跨 VT；無「GPR＋隨機選點」對照 |

**引用時避開的數字**

- LIBMixer：8.21 個百分點是 Power，不是 Timing；2.23 倍、1.08 個百分點、以 ns 標示的 Timing MAE 都不引用。
- Klemme 2020 的 R² 只從原文引用。Ma 2023 p.4 的轉述把電容與時序對調了。
- Bai：摘要的 27% 是模擬次數，總時間平均是 44.4%（p.6 表 4）。
- Raslan：結論的 1.4% 與表 3 的 1.41% 不一致，用表格值。

**新穎性措辭**：「就檢索所及，尚未見到在 ASAP7 函式庫上，以整個 VT 類別留出、並分內插與外插評估 NLDM delay 預測的研究。」不寫「第一個在 ASAP7 做跨 VT」。

## 6. 預定圖表

| 編號 | 內容 | 資料來源 | 狀態 |
|---|---|---|---|
| 圖 1-1 | 問題示意：三個 VT 已有表，預測第四個 | 手繪 | 可做 |
| 表 2-1 | 相關研究比較表 | 第 5 節 | 可做 |
| 表 2-2 | 四種 VT 的電晶體特性 | ASAP7 p.9 表 3–4 | 可做 |
| 表 3-1 | 資料集組成（family、type、cell、列數） | `cell_type_catalog.csv` | 可做 |
| 圖 3-1 | L1 MLP 架構與輸入特徵 | `src/plan_v4_train.py` | 可做 |
| 表 3-2 | Ridge+ A 與 LIBMixer 差異 | `RIDGEPLUS_SPEC.md` §4 | 可做，需先更新變體與 batch norm 描述 |
| 圖 4-1 | E2 四折與驗證 VT 輪替 | `src/plan_v4_splits.py` | 可做 |
| 表 4-1 | 資訊層級與各方法可用資料 | S4 | 可做 |
| 表 5-1 | E1 結果 | `summary.md` | 基準已有；MLP 待跑 |
| 表 5-2 | E2 主表 | 各方法 `E2.jsonl`（驗證 VT 等權） | 基準已有；MLP 待跑 |
| 表 5-3 | E2 四折 | 同上 | 基準已有；MLP 待跑 |
| 圖 5-1 | 四折 × 方法的 MAE 圖 | 同上 | 基準可先出圖 |
| 圖 5-2 | MAE 對 P99RE 散布圖，呈現取捨 | 同上 | 基準可先出圖 |
| 表 5-4 | 調參前後與每折選中設定 | M2-10 | 待跑 |
| 圖 5-3 | 依 family × corner 的誤差熱圖 | M5-01 | 待跑 |
| 表 5-5 | 最差 10 個 type | M5-01 | 待跑 |
| 圖 5-4 | SRAM 折 rise/fall 誤差（選做） | 桌機既有預測檔 | 選做 |

## 7. 不可宣稱清單

1. ANN 比 NLDM 查表準，或能取代查表。
2. 第一個在 ASAP7 做跨 VT、第一個用已知模型預測當特徵、第一個測未見 PVT corner。
3. 本研究重現了 LIBMixer 或其 Ridge+。
4. MLP（Tier 1）與 `vt_ratio`（Tier 3）「持平」、「相當」或「勝過同層級方法」。跨層比較必須註明資訊不同。
5. 模型學到溫度或電壓的個別效應。三個 corner 的 P/V/T 共線。
6. 結果適用於其他製程、量產製程、循序元件、transition 或 power。
7. 結果可用於 sign-off，或 path delay 也同樣準。沒有做 STA。
8. SRAM 折誤差是由 LDD 造成。目前只是假說。
9. 「顯著」優於。沒有做假設檢定，只描述差距與變異。
10. 本研究數字優於或劣於文獻數字，或文獻已證明 ridge 與神經網路誰較好。
11. 四種 VT 等距。序號 0–3 是編碼選擇。
12. Tier 1 完全沒看過該 cell。同 cell 在其他 VT 的表在訓練集內。

## 8. 口試可能問題

| 問題 | 回答方向 |
|---|---|
| 為什麼不用 SPICE 當標準答案？ | 研究的是預測尚未特性化的函式庫表值，`.lib` 就是目標。因此不主張比查表準。 |
| `vt_ratio` 又簡單又準，為什麼要 MLP？ | 它需要目標 VT 的 4 顆校準 cell 與 reference 表。L1 MLP 回答沒有這些資訊時能做到多少；REF-T3 回答資訊相同時 MLP 有沒有額外增益。若結果是比例法較好，就直接說建議用比例法。 |
| 直接取兩側相鄰 VT 的平均呢？ | 驗證報告的事後診斷顯示內插折為 4.09（LVT）／4.54（RVT）ps，是很強的簡單做法。它需要兩側的表，而且不適用外插。是否放進正文由使用者決定。 |
| MLP 為何不給 reference 表？ | 兩種都做：L1 MLP 不給，REF-T3 給 reference 與校準 cell，並與 `vt_ratio` 同層比較。只給 reference 的 REF-T2 列為選做；承認與 Ridge+ 的比較混合了模型與資訊兩個因素。 |
| 只有四折，結論可靠嗎？ | 逐折列出，不做母體推論。163 顆 cell 與 5 seeds 描述變異，但不能代表更多 VT。 |
| 為什麼 SLVT、SRAM 叫外插？ | 在 VT 序號上位於訓練範圍之外。SRAM 還有額外的製程差異。 |
| 為什麼是 86 個模型，不是一個？ | 同 type 的輸入結構相同，且與 ridge 基準粒度一致。合併成較大模型列為選做。維護成本是限制。 |
| 有沒有資料洩漏？ | test VT 的 delay 與自身 pin cap 不進模型，並有竄改測試。調參只用內層驗證 VT。主動揭露 Ridge+ 變體是用四折合併驗證選出。 |
| 調參次數公平嗎？ | 附表列出各方法組數：ridge 10 個 α、LightGBM 4 組、MLP 7 組。 |
| 和 LIBMixer 差在哪？ | 它切 PVT 組合，且使用 reference；本研究留出整個 VT，並分資訊層級。數字不能並列。 |
| 為什麼 LightGBM 在 E1 好、E2 差？ | E1 是在看過的條件間補值。E2 只有離散 VT，樹的切分落到相鄰 VT。 |

## 9. 建議寫作順序

1. **第 2 章**（現在可寫）：先放比較表，再寫四類文字。與精讀 HTML 對照。
2. **第 3 章**：3.1、3.2、3.4、3.5，趁記憶清楚先寫 Ridge+ 的改編與差異。
3. **第 4 章**：切分、層級、指標。這章寫清楚，結果章會短很多。
4. **第 5 章骨架**：填好基準、畫圖 5-1 與 5-2，MLP 留空。
5. **第 1 章** 1.1–1.3 初稿，送老師確認題目與範圍。
6. M2-05、M2-10 完成後：補第 5 章，依情境寫第 6 章。
7. 結果凍結後：第 7 章、1.4 貢獻、摘要。

**待補引用**：AdamW 優化器與 PyTorch 的正式出處，以及 STA／NLDM 的教科書來源，目前下載紀錄中都沒有成功取得的項目，需另外補。
