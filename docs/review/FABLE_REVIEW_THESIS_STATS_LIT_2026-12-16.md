> 來源：Fable 子代理唯讀審查（2026-12-16），依 Opus 摘要與原始檔核對產出。內容為審查意見，**不是使用者決定**；
> 已定案前提：macro R²、範圍=ASAP7 跨 VT、Ridge+ 未決。事實與推測已由審查者分開標示，採用前請回原始檔核對。

# 論文論述、新穎性、統計與文獻審查報告（口試委員／期刊審查者視角）

- 日期：2026-12-16。範圍：`C:\Users\ruru8\claude_project\nldm_ann`，唯讀，未改任何專案檔。
- 已定案前提（不質疑）：R² 一律 macro R²；ASAP7 跨 VT（E2）唯一必做，其餘附錄或選做；Ridge+（M1-05）未決，本報告只列利弊，不代選。
- 標示規則：
  - **[事實‧一手]**：我本次直接讀原文或跑 grep／pdftotext 確認。
  - **[事實‧轉述]**：取自兩份消化摘要，我沒有回原文核對。
  - **[推測]**：我的推論，寫進論文前要再查證。
- 嚴重度：**必改**（不改會被口試或審查直接擊中）／**建議**／**可延後**。
- 代號：REV = `docs/PLAN_v4_REVISION_2026-12-11.md`；EPLAN = `docs/experiment-plan/EXPERIMENT_PLAN.md`；M1SUM = `experiments/plan_v4/m1/summary.md`；M1RES = `docs/RESULTS_PLAN_v4_M1_BASELINES_ANALYSIS_2026-12-11.md`；LITREP = `reports/NLDM 機器學習時序文獻.md`。

---

## 0. 總評

1. **目前沒有任何 ANN 的 E2 test 結果**，論文主軸的三條判準（REV §H-3）全部是空的。現在能辯護的只有「評估協定＋基準結果」與一個 Nangate45 負結果。[事實‧一手：REV §H-2、M1SUM 只含 lut／ridge／lgbm／ratio]
2. **題目與證據不對應**。題目是「以 ANN 取代 NLDM 查表」，但 E2 的情境是留出的 VT 根本沒有表，ground truth 是 `.lib` 本身，沒有 SPICE。這個實驗回答的是「能否預測尚未特性化的 VT 的 library」，不是「ANN 比查表準」。
3. **本次回原文發現三件會改變新穎性論述的事**（見 §2）：
   - Tang 2025 做的是跨 timing arc 的遷移、隨機 70/30 切分，沒有留出 VT。
   - ASAP7 的 SRAM VT 不只是功函數不同，還拿掉 LDD implant。
   - LIBMixer 的功函數有 41 個取樣值，測試用的 5 個值在訓練中都出現過。
4. 統計上，E2 能做 cell 層級的配對區間，但**不能對「VT」做任何推論**：只有 4 折，其中 SRAM 一折在物理上就是另一種元件。

---

## 1. 可以主張什麼、不能主張什麼

### 1.1 主張草案（5 條，附措辭強度）

| # | 主張草案 | 現在能否寫 | 建議措辭強度 | 證據出處 |
|---|---|---|---|---|
| P1 | 在 ASAP7 combinational delay（167 cells、4 VT、3 corner）上，建立一套無 pin cap 洩漏、依推論時可用資訊分三層（Tier）的 leave-one-VT-out 評估協定，並公開四個基準的結果。 | **可以，現在就能寫** | 強（描述性事實）。寫「提出並執行」，不要寫「首創」。 | EPLAN L147–160；REV §B-1、§B-3；M1SUM |
| P2 | 在這套協定下，樹模型（LightGBM）在表內內插最好（E1 1.21 ps），但在 VT 軸上最差（19.23／21.02 ps）；log 域二次 Ridge 是無 reference 組最強（8.49／13.64 ps）；只用 4 顆校準 cell 的比例法達到 3.47／5.84 ps。 | **可以** | 中強。限定「在本資料與本協定下」。LightGBM 失效的**原因**只能寫成假說（見 1.3 第 7 點）。 | M1SUM L9、L15–16、L43–44、L55–56 |
| P3 | 無 reference 的 L1 MLP 在 E2 的 macro MAE 低於 `ridge_log_quad` 與 `lgbm`。 | **不能，待 M2-05** | 視結果。贏了寫「在 163 個 cell 上低 x ps（95% cell-bootstrap CI [a, b]）」；不要寫「ANN 具備跨 VT 泛化能力」。 | 無 |
| P4 | 在相同 reference 資訊下，MLP 與比例法的比較（勝、平、負三種結局都要有對應寫法）。 | **不能，待 M2-REF；且 Tier 對位未定** | 視結果。輸了就寫「簡單比例法是強基準，ANN 的價值限於無 reference 情境」，REV §H-3 已承諾不硬拗。 | REV §B-3、§H-3 |
| P5 | 邊界主張：表已存在時，查表很難被取代（Nangate45 per-table MLP 的 MAE 是 LUT 的 4.7–9.9 倍）；ASAP7 的 3 個 corner 的 P／V／T 完全共線，無法支持任何跨溫度或跨 PVT 的結論。 | **可以** | 強（負結果與限制）。Nangate45 只能當動機，不能外推到 7nm。 | [事實‧轉述] 簡報包表 T0；REV §A-1 |

### 1.2 P4 的三種結局（建議事先寫進計畫）

- **勝**：「在 reference 資訊相同的條件下，MLP 的 macro MAE 低於比例法」。必須同時報 P99RE，因為比例法的尾端不佳（見 1.3 第 5 點）。
- **平**：必須先定義「持平」的容許差（non-inferiority margin）。REV §H-3 只寫「持平或更好」，沒有數字。見 §3.4。
- **負**：改寫為「互補」。此時 P1、P2、P5 仍成立，論文定位變成「評估協定與基準研究」。

### 1.3 現在不能主張的事（必改：從所有草稿與簡報中移除）

| # | 不能主張 | 為什麼 | 證據 |
|---|---|---|---|
| 1 | 「ANN 取代 NLDM 查表」或「ANN 比 NLDM 準」 | ground truth 是 `.lib` 表本身，沒有 SPICE，也沒有格點之間的真值。E1 的 `lut_linear` 只用每表 25 點做散點分段線性內插，不是真實 NLDM 的用法（真實用法是 49 點全用）。 | EPLAN L122、L127；[事實‧轉述] runbook L35 |
| 2 | 「跨 VT 泛化」的一般性結論 | 只有 4 個 VT、1 個預測性 PDK、只做 combinational delay。 | EPLAN L108 |
| 3 | 「外插比內插難」 | 逐折數字不支持：`ridge_log_quad` 的 SLVT（外插）8.19 ps 低於 RVT（內插）9.41 ps；`lgbm` 的 SLVT 11.11 ps 遠低於 LVT 19.24 ps。外插平均是被 SRAM 一折拉高的。 | [事實‧一手] M1RES L138–149 |
| 4 | 「首次把 VT 當變數」 | LIBMixer 掃功函數來調 Vth；Tang 2025 的 Table 1 把 Fast／Slow 元件的 Vth 與功函數列為製程參數；Klemme 2021 用 ΔVth 當輸入。 | [事實‧一手] LIBMixer §4.1.1；Tang 2025 §3.1、Table 1 |
| 5 | 「比例法全面最好」 | 只在 MAE 成立。P99RE：`vt_ratio` 外插 126.9% 高於 `ridge_log_quad` 108.0%；內插 52.1% 高於 45.3%。逐折 SLVT 為 219.6% 對 139.9%。 | [事實‧一手] M1SUM L43–44、L55–56；M1RES L136、L140 |
| 6 | 「已堵住 Anti-claim A1」 | A1 的排除條件含 Ridge+ 與 ANN 對決；兩者都還沒有。 | EPLAN L71；M1SUM L5 |
| 7 | 「LightGBM 在 VT 軸上只是照抄相鄰 VT」 | LVT 19.2354 與 RVT 19.2340 幾乎相同是事實；「照抄」是 M1RES 的解釋，驗證項 V-B11 沒有結案紀錄。 | [事實‧一手] M1RES L146–147、L174；[事實‧轉述] 驗證清單無結果檔 |
| 8 | sign-off 可用、節省特性化成本 x 倍 | 沒有 STA 驗證；沒有量過任何 SPICE 成本；尾端相對誤差動輒超過 100%。 | M1SUM P99RE 欄 |
| 9 | 任何 v1 數字（13.06／22.33／25.63／35.42 ps、Global Ridge 67.82／77.12 ps） | v1 有 95.46% 特徵衝突、混 delay 與 transition、pin cap 洩漏。 | EPLAN L18；REV §E-3 |
| 10 | 「MLP 會落在 0.8–1.3 ps」 | REV §D-5 第 5 點明說沒有根據。 | REV L227 |
| 11 | 以 seed 標準差宣稱顯著 | E2 的 Ridge／LGBM 每折只有 2 個相異結果。 | M1SUM L4 |

### 1.4 論述層級的修法

- **必改｜重新定題**。建議把問題寫成「對尚未特性化的 VT 預測 NLDM delay 表」，把「取代查表」降為動機與負結果（P5）。題目最終用字由使用者與指導教授決定；我只指出目前題目與 E2 的證據對不上。
- **必改｜補使用情境**。口試一定會問「晶圓廠本來就會特性化每個 VT，為何要預測」。目前文件中找不到這段動機。可用的出處：LIBMixer 的 design space optimization、DTCO 早期探索。[推測] 需要一段具體情境（例如新增一個 VT 選項時先用少量 cell 評估）。
- **必改｜Tier 1 的現實性**。REV §B-3 自己寫「Tier 1 的設定本身就不貼近業界用法」。論文要正面承認，並把 Tier 1 定位為「資訊下限」而不是實務方案。
- **建議｜把評估協定獨立成一章或一節**。目前唯一站得住的貢獻是協定，值得放在方法之前。

---

## 2. 新穎性威脅、區隔策略與書目

### 2.1 本次回原文的發現（PDF 以 pdftotext 抽文字，符號有亂碼，數值請再對原檔）

**Tang et al. 2025**（`docs/literature/pdf/reading_list/04_2025_Tang_KnowledgeTransferLibChar.pdf`）[事實‧一手]

- 書目確認：Zhengguang Tang, Cong Li, Guangxin Guo, Mingyu Ma, Hailong You, Xiaoling Lin，*Microelectronics Journal* 156 (2025) 106542，DOI 10.1016/j.mejo.2024.106542。期刊是 MEJ，不是 *Integration*。
- 做法：每個 timing arc 是一個學習任務；用 Wasserstein 距離挑相似的來源 arc；把來源模型的預測當成額外特徵（PRED）。
- 資料：Nangate 45 nm 與 14 nm，48 cells、213 arcs；每個技術 48 個 PVT corner（3 電壓 × 4 溫度 × 4 製程型態）。特徵是 corner 參數，標籤是 7×7 表。
- 切分：每個 arc 內**隨機** 30% 當測試。沒有留出任何 Vth 或元件型態。指標是 RMSE。
- 與 Vth 的關係：Table 1 把 Fast／Slow 元件的 Vth（45 nm）與功函數（14 nm）列為製程參數。
- **判斷**：對「leave-one-VT-out」不構成直接前例，威脅比 LITREP L37、L140 的估計低。但它確實把 Vth／功函數當輸入，所以「首次處理 VT」不能寫。
- **對 Ridge+ 選項 (ii) 的影響**：Tang 的 PRED 是「同一 corner、不同 arc」的來源預測。專案裡的選項 (ii) 是「同一 cell、reference VT」的預測（READING_PLAN L26）。兩者不是同一件事。若選 (ii)，必須寫成「改編自 Tang 的 PRED」，不能寫「依 Tang 2025」。

**Clark et al. 2016 §6**（`docs/literature/pdf/2016_Clark_ASAP7.pdf`）[事實‧一手]

- 四種元件依驅動能力遞減為 SLVT、LVT、RVT、SRAM。
- 低漏電元件「主要靠功函數工程」；SRAM 元件則是「功函數改變**加上移除 LDD implant**」，後者使有效通道長度變長、GIDL 與 overlap 電容下降。
- **判斷**：
  - SLVT／LVT／RVT 之間確實是功函數的離散取樣。「VT 就是 Vth 的取樣」這個質疑對這三者成立。
  - SRAM 是結構不同的元件。這解釋了 SRAM 折為何最難，也表示 `vt_ordinal` 把四者當等距（0、1、2、3）在物理上站不住。[推測：因果關係尚未用資料驗證]
  - 這段可以直接用來回答 LITREP L140 留下的「待確認」。

**LIBMixer**（`docs/literature/pdf/reading_list/01_2025_Lee_LIBMixer_ASPDAC.pdf`）[事實‧一手]

- 功函數 4.250–4.450、步距 0.005，共 41 個值；電壓 5 個、溫度 5 個，合計 1025 組。
- 測試集是 5 個功函數值 × 3 電壓 × 3 溫度 = 45 組，從訓練中排除；其餘 980 組切 800／180。這 5 個功函數值在其他電壓溫度組合下仍出現在訓練中。
- 資料是作者自己用 BSIM-CMG 與 SiliconSmart 特性化的，198 cells，含 sequential；不是公開的 ASAP7 `.lib`。
- Ridge+ 的定義只有一句：對 Ridge 加上 log normalization 與 residual connection。
- **論文與投影片數字不同**：論文本文寫 Ridge 的 test MSE 約為 LIBMixer 的 2.23 倍、產生 library 平均 111.0 秒對 golden 約 3,500 秒（31.5 倍）、Ridge+ 讓 MAPE 最多降 8.21%。LITREP L11、L44 引的「MAE 0.04 倍、27.7 秒對 7200 秒、0.28 倍」來自投影片。

### 2.2 威脅分級

| 文獻 | 威脅 | 理由 | 區隔寫法 |
|---|---|---|---|
| LIBMixer（ASP-DAC 2025） | **高** | 同 PDK、有 reference、掃功函數、已有 Ridge+。若做 M2-REF，方法面非常接近。 | 它是 41 個功函數值的密集格點、留出的是組合；本研究只有 4 個具名 VT、留出整個 VT，其中一個結構不同。它用自建 library；本研究用公開 `.lib`，可重現。不比模型，比協定。 |
| Klemme & Amrouch 2021（TCAS-I 68） | **高** | ΔVth 當連續輸入，有 STA 驗證，程式開源。 | 同上：連續密集取樣對 4 個離散點。要先讀它的測試點是否落在訓練範圍內。**尚未精讀**。 |
| Klemme & Amrouch 2022（TCAS-I 69） | 中（未取得） | 題目含 aging-aware 與 learning strategies，可能討論取樣與外插。 | 未讀不能下結論。 |
| Tang 2025（MEJ） | **中低**（原估最高） | 跨 arc、隨機切分。見 2.1。 | 「來源預測當特徵」的概念相近，引用並說明來源不同。 |
| Tang et al. 2024（TCAS-II 71, 1156–1160，半監督遷移、aging-aware） | **未知，需查** | Tang 2025 的參考文獻 [15]。專案文獻清單中找不到這篇。aging 等同 Vth 漂移，可能更接近跨 VT。 | 取得後再判斷。 |
| Raslan & Ismail 2023（DL-NLDM） | 中 | 逐點取代 LUT 的直接前例。它對 SPICE 比，本研究沒有 SPICE。 | 承認前例；本研究不主張比 LUT 準。 |
| Amuru et al. 2024（TODAES 29(6)） | 中（未讀） | PVT-aware 遷移。 | 未讀不能下結論。 |
| EPiCell（DAC 2026） | 未知（未讀） | 引用 LIBMixer。 | 同上。 |
| Ma et al.（GNN） | 低（對 E2） | 主要威脅 E3（drive strength 插值），E3 已降附錄。 | 附錄討論。 |
| Aadam（ICCAD 2020） | 低（對 E2） | 輸入含 Vth，但 M4 已降選做。 | 相關研究一段。 |
| Kim et al. 2021（IEEE Access） | 低 | `vt_ratio` 的依據，對象是 PVT corner。 | 說明是借用 derating 概念。 |

### 2.3 區隔策略

- **必改｜不寫「首次」**。寫「就作者在〔資料庫清單〕於〔日期〕的檢索所及，未見以具名 VT 為留出單位的評估」。
- **必改｜補 IEEE Xplore 與 ACM DL 的精確檢索**。LITREP L3 自己承認沒做。建議關鍵字：`threshold voltage`／`multi-Vt`／`VT flavor`／`work function` × `cell library characterization`／`liberty`／`standard cell` × `machine learning`／`transfer`／`unseen`。檢索式、日期、命中數寫進附錄。
- **建議｜新穎性寫成三點，全部屬於協定層面**：
  1. 留出單位是整個具名 VT，且分開報告四折。
  2. 依推論時可用資訊分 Tier，並放入只需 4 顆校準 cell 的比例法當強基準。
  3. 公開 `.lib`、無洩漏檢查、cell 層級的不確定性報告。
- **建議｜準備退路**。若精讀後發現 Klemme 2021／2022 已做離散元件型態留出，貢獻就收窄為「在公開 7 nm library 上的可重現基準研究」。

### 2.4 必須優先精讀（依對主張的影響排序）

1. **Klemme & Amrouch 2021**：測試條件是否在訓練的 ΔVth 範圍內。這是目前最不確定的威脅。
2. **LIBMixer §4.1、Table 3、Table 5、Appendix**：確認上面的切分描述，並以論文數字取代投影片數字。
3. **Tang 2025 全文與其 [15]**：我只讀了前半與參考文獻；Algorithm 1 與 §4 要完整讀。
4. **Clark 2016 §6 與 Fig. 8**：把四個 VT 的物理差異寫進方法章。
5. **Klemme & Amrouch 2022**：先取得。
6. **Amuru 2024、EPiCell 2026**：各確認一句「有沒有留出 VT 或 size」。
7. **Raslan & Ismail 2023**：確認它的 ground truth、網路與切分。
8. **Kim 2021**：取 conventional derating 的誤差數字，給 `vt_ratio` 一個對照。

READING_PLAN 的 8 篇狀態全部是 `[ ]`，比較表與「我的論文主張」欄空白。[事實‧一手] `docs/literature/READING_PLAN_2026-12-05.md` L10–17、L34–49。**必改**：比較表至少填完第 1–5 列，才能動筆寫相關研究。

### 2.5 書目與引述錯誤清單

| # | 位置 | 問題 | 正確或待查 | 嚴重度 |
|---|---|---|---|---|
| B1 | `docs/LITERATURE_NOTES.md` L3 | DL-NLDM 作者寫成 Klemme & Amrouch、2022 | Waseem Raslan, Yehea Ismail，*Ain Shams Eng. J.* 14(1) (2023) 101828，DOI 10.1016/j.asej.2022.101828（`SELECTED_PAPERS.md` L48–49 已更正） | 必改 |
| B2 | `README.md` L235 | 同上 | 同上 | 必改 |
| B3 | LITREP L37 | Tang 寫「作者未確認、推測為 *Integration*」 | 見 2.1，已由 PDF 首頁確認 | 必改 |
| B4 | LITREP L38 | 10.1145/3689435 標「未驗證、作者未確認」 | Amuru, Vechalapu, Abbas，ACM TODAES 29(6) art. 101, 2024（`DOWNLOAD_LOG.md` #34） | 必改 |
| B5 | LITREP L52 | Cross-Corner 作者「推測為 Byungha Joo」 | 第一作者 Kwangsu Kim，共 6 人（`DOWNLOAD_LOG.md` #25） | 必改 |
| B6 | LITREP L133 | Rapp survey 漏列最後作者 | 加 Jörg Henkel，共 7 人（`DOWNLOAD_LOG.md` #67） | 建議 |
| B7 | LITREP L11、L44 | LIBMixer 的數字來自投影片 | 改引論文本文數字（見 2.1），或明寫出處是投影片 | 必改 |
| B8 | `README.md` L42–47 | 「DL-WFDM」與「GNN 誤差降 67–80%、100×」沒有出處 | 80% 與 67% 正好是 Tang 2025 摘要的數字（45 nm 與 14 nm）。[推測] 可能是誤植到 GNN 列。整張表建議刪除。 | 必改 |
| B9 | `README.md` L45 | DL-NLDM「~1.4%」 | LITREP L11 寫的是「對 SPICE 最高 1.4%」，是最大值不是平均。需對原文。 | 建議 |
| B10 | Ma et al. | 三個版本混用：ASP-DAC 2024（題目不同）、arXiv 2312.12784、*Integration* 101 (2025)；作者名單差一位 | 選定一個版本引用；「512 個 corner、MAPE ≤ 0.95%」要標明出自哪一版 | 建議 |
| B11 | Bai et al. | arXiv 2505.10799 與 MLCAD 2024 是否同一篇未確認；READING_PLAN 寫 MLCAD 2024，LITREP 寫 2025 arXiv | 兩份 PDF 都在手，對一次即可 | 建議 |
| B12 | Klemme & Amrouch 2022 | 專案內題目被截斷 | Tang 2025 參考文獻 [13]：*Efficient learning strategies for machine learning-based characterization of aging-aware cell libraries*，IEEE TCAS-I 69 (2022) 5233–5246，DOI 10.1109/TCSI.2022.3201431。**我是從 Tang 的參考文獻讀到的，屬二手，引用前對出版社頁面。** | 建議 |
| B13 | `digest_thesis.md` §4a | 「Klemme TCSII 2022（sensitivity）」 | Tang 2025 參考文獻 [14] 的作者是 X. Zhang 等，TCAS-II 70 (2023) 721–725，DOI 10.1109/TCSII.2022.3212123。[推測] 摘要把作者寫錯；專案內 `PAPER_DOWNLOAD_STATUS.md` L15 只列題目與 DOI。 | 建議 |
| B14 | LITREP L160 | 「兩篇種子已經讀過」 | 與 LITREP L17–18（全文未取得、Appendix 未讀）及 READING_PLAN 全空矛盾 | 必改 |
| B15 | `docs/PLAN_v4_HIERARCHICAL_MERGE_SIGNOFF.md` L11 | 「LIBMixer 全文精讀」 | 同上矛盾 | 建議 |
| B16 | `docs/SELECTED_PAPERS.md` L9、L20 | Tang「待取得」；LIBMixer 在 `papers/LIBMixer_2025.pdf` | Tang 已在 `reading_list/04_…`；`papers/` 下只有 `README.md` [事實‧一手 Glob] | 建議 |
| B17 | LITREP L3、L177 | 標題與摘要以「三個賣點、五個 baseline」立論 | 依 REV §H，單調與 conformal 已降選做，主表基準是 4 個 | 必改（重寫摘要段） |
| B18 | 統計方法引用 | Koehn 2004 未取得；Efron 1979 DOI 未查 | cluster bootstrap 與多重比較需要正式出處。[推測，憑記憶，需查證] Efron & Tibshirani 1993、Davison & Hinkley 1997、Holm 1979 | 建議 |
| B19 | Vashishtha ICCAD 2017 | 頁碼來自搜尋彙整 | 對 PDF 首頁 | 可延後 |

---

## 3. 統計報告：E2 怎麼做才不過度宣稱

### 3.1 資料結構的事實

- E2 有 4 折；主表範圍是 163 個 cell（排除 4 顆校準 cell）× reference 有對應的列。[EPLAN L156、L160]
- 同一個 `cell_base` 在四折都出現（每折是它的一個 VT 版本）。
- Ridge／LGBM：seeds 11／37／71 共用一個計算，23／53 共用另一個，每折只有 2 個相異結果。`vt_ratio` 是確定性的，1 個結果。[M1SUM L4、L55]
- seed 標準差因此沒有統計意義：`lgbm` 內插 sd 0.0009、`ridge_log_quad` 外插 sd 0.0057，只反映「選哪個 VT 當驗證」。[M1SUM L16、L43]
- 專案的 `.py` 檔中搜不到 `bootstrap`。[事實‧一手 Grep，0 筆] bootstrap 尚未實作。
- M1 有存預測檔（M1SUM L64「1317 runs rechecked from saved predictions」），所以基準的 cell 層級誤差可以事後算。**MLP 的 run 必須同樣存逐 cell 的誤差或預測。**（必改）

### 3.2 建議的區間做法（必改：取代 EPLAN L164 的 seed × fold 配對 t-CI）

1. 對每個方法 m、折 f、cell c，先把 seed 平均：`e[m,f,c]`。
   - 確定性方法的 5 個 seed 其實是 3 份加 2 份相同的值。要事先決定是照 5 個平均（與 M1SUM 一致），還是對 2 種驗證配置等權。兩者擇一，寫進計畫。
2. 配對差 `d[f,c] = e[A,f,c] − e[B,f,c]`。
3. 統計量：每折 `Δ_f = mean_c d[f,c]`；另報比值 `R_f = mean_c e[A] / mean_c e[B]`。
4. **以 `cell_base` 為抽樣單位重抽**（10,000 次、固定亂數種子）。同一次重抽的 cell 清單同時套用到兩個方法與四個折，保留方法間與折間的相關。
5. 取百分位 95% 區間；BCa 當敏感度檢查。每個 cell 的 MAE 分布右偏，兩者可能有差。

### 3.3 必須一起報的三個敏感度

- **以 function type（86 個）為抽樣單位**。同一 type 不同 drive 的 cell 高度相關，cell 層級區間偏窄。兩種區間都報；結論不一致時採較保守的一種。[推測：相關程度未量測]
- **seed 變異另外報**。MLP 有真實的 seed 變異。報各 seed 的 macro MAE 最小值與最大值，以及「幾個 seed 的方向一致」。不要把 seed 變異和 cell 抽樣變異混成一個區間；要合併就用兩層 bootstrap，並寫明。
- **依 family 分層重抽**。四個 family 的 cell 數差很多（INVBUF 37、SIMPLE 54、AO 42、OA 34），分層可避免某次重抽幾乎沒有某個 family。

### 3.4 措辭與推論範圍

- 區間的意義：**在這 4 個 VT、這個 library 之下，對「類似這 163 個 cell 的 cell 母體」的不確定性**。它不涵蓋新的 VT、新的 PDK。
- 四折逐一報告，不對「VT」做檢定。4 個折做符號檢定，雙尾 p 最小是 0.125，沒有意義。
- 「內插／外插平均」各只有 2 折，只能當描述。建議另加一種分組：**功函數三折（SLVT、LVT、RVT）對 SRAM 折**。這個分組是看過 M1 結果與 Clark §6 之後才想到的，論文要註明是事後分組。
- 寫法範例：
  - 可以：「在 163 個 cell 上，A 的 macro MAE 比 B 低 x ps（95% cell-bootstrap CI [a, b]；type 層級 [a′, b′]）」。
  - 不可以：「A 顯著優於 B」「A 具備跨 VT 泛化能力」。
- **「持平」要有數字**（必改，由使用者決定）。可選的依據：
  - 相對 10%：與 EPLAN L136 的 1.10 比值門檻一致。
  - 絕對值：以 `vt_ratio` 更換校準 cell 組時自身的變動幅度為尺度，內插 3.22–3.84 ps、外插 5.25–6.19 ps [M1SUM L57–62]，即約 ±0.3 至 ±0.6 ps。
  - 兩者都要在看到 M2 test 結果之前鎖定。

### 3.5 是否採用 statistical-analysis 方法學

**結論：採用它的紀律，不採用它預設的檢定。**

| 項目 | 建議 | 嚴重度 |
|---|---|---|
| 效應量 | 必報。主效應量用配對差（ps）與比值，各附區間。另報「A 較好的 cell 比例」與每 cell 差的中位數。標準化效應量（Cohen 類）不建議當主指標，分布右偏時不好解讀。 | 必改 |
| 多重比較 | 事先宣告**確認性比較**共 6 個：{MLP 對 `ridge_log_quad`、MLP 對 `lgbm`、REF-MLP 對 `vt_ratio`} × {內插、外插}。這 6 個做 Holm 校正，或直接報 Bonferroni 調整後的區間。 | 必改 |
| 其餘比較 | 逐折、逐 family、P99RE、macro R²、調參前後、消融，一律標「探索性、未校正」。 | 必改 |
| t 檢定／ANOVA | 不適用。seed 不是獨立重複，折不是隨機樣本，格點之間不獨立。 | — |
| Wilcoxon signed-rank（以 cell 為單位） | 可當次要檢查，同樣受 type 內相關影響。 | 可延後 |
| 檢定力分析 | 不需要。cell 數固定，折數無法增加。寫成限制即可。 | — |

### 3.6 其他指標的注意事項

- **macro R²**：接近上限時（0.98–0.99）鑑別力低，不要用它排名。照 REV §C-4 在附錄列出 R² < 0 的 cell 數。區間用同一套 bootstrap。
- **macro P99RE**：很不穩定（`vt_ratio` 在 SLVT 是 219.6%，在 SRAM 是 34.3%）。一定要附區間，並重申只在 |y| ≥ 1 ps 計算。
- **跨折比較 MAE**：SLVT 最快、SRAM 最慢，絕對 MAE 會隨 delay 大小變動。[推測：依 Clark §6 的驅動能力順序] 跨折比較時要同時看相對誤差。
- **調參前後對照**（建議，先釐清）：REV §D-1 把「調參前」鎖在 `micro_batch=8192、patience=20`、預設 200 epochs。同樣的組合在 M0-03 被判定未收斂（15 個 run 中 14 個停在 193–200 epoch），之後改用 3000／150／1024。[事實‧一手] `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` L352、L358。若拿未收斂的設定當「調參前」，改善幅度會被灌水。

---

## 4. 舊文件與現行 v4 口徑的衝突清單

「重寫」＝內容要改成現行口徑；「標 deprecated」＝檔首加一行註記並指向 REV §H，不改內文；「局部修」＝只改指定段落。

| 檔案 | 主要衝突 | 處置 | 嚴重度 |
|---|---|---|---|
| `README.md` | L3–5 主題仍是 unseen cell／corner 與 GF180；L42–47 無出處的比較表；L51–55「復現 DL-NLDM／DL-WFDM」；L219–223 micro 與 macro 並報；L235 作者錯誤；L259–263 仍以 40 個 v1 run 為正式實驗 | **重寫**（至少頂部、§1.2–1.3、§6、§7） | 必改 |
| `docs/RESEARCH_CONTRACT.md` | RQ 與 H1–H3 是 v1；輸入含連續 V、T 與 SS=−1／TT=0／FF=+1（v4 是 FF=0／TT=1／SS=2，方向相反）；指標含 sMAPE；L68–69 micro 與 macro 都報；L71 用 paired seed differences | **重寫**為 v4 契約。REV §E-2 第 1 步已要求，尚未執行。R² 規則必須在 M2 test 結果之前寫入（REV §C-4）。 | 必改 |
| `docs/experiment-plan/EXPERIMENT_PLAN.md` | L1、L5 題目與 thesis statement 是「階層式合併＋sign-off」；L58–63 Claim Map；Block 3–5 仍是 MUST-RUN；L130、L162 只寫「R²」；L164 統計方法；L127 稱 `bilinear LUT`（實作是散點分段線性）；L133 架構範圍；M1 GO 仍綁 M1-05 | **重寫** Claim Map、Storyline、Statistics、Metrics；其餘 Block 加降級註記 | 必改 |
| `docs/experiment-plan/EXPERIMENT_TRACKER.md` | M1-01~04 仍標 READY；M1-05 的阻擋原因寫錯；M4 全部 MUST-RUN [事實‧轉述] | **局部修**狀態欄 | 必改 |
| `docs/GOAL_DRIVEN_PLAN.md` | Goal、DoD、M3 Gate 全是 v1（四組 split、micro 與 macro、sMAPE、GF180、OpenSTA 必做） | **標 deprecated** | 必改 |
| `docs/LITERATURE_NOTES.md` | 作者錯誤；L43–51 描述 v1 設計；L48 micro 與 macro | **標 deprecated**，內容併入新的相關研究筆記 | 必改 |
| `docs/PLAN_v4_HIERARCHICAL_MERGE_SIGNOFF.md` | 狀態仍是 LOCKED v4.2；§1.3 區隔表的四項差異（無 reference、合併粒度、區間、物理一致性）多數已降級；RQ1–4、H1–4 | **標 deprecated（被 REV §H 取代）**；§1.3 區隔表在論文中重寫 | 必改 |
| `docs/PLAN_v4_REVISION_2026-12-11.md` | L5 摘要仍寫「跨 VT＋跨溫度」；§B-2 寫 MLP 沒有重訓（之後已實作）且建議用中位數 epoch（實作是同 seed 的 `best_epoch`）；§C-1、§C-3 仍提 ET [後兩項為事實‧轉述] | **局部修**：各處加「已被 §H 取代」或「已實作」註記 | 建議 |
| `docs/RESULTS_PLAN_v4_M1_BASELINES_ANALYSIS_2026-12-11.md` | 保留「MLP 0.8–1.3 ps」推估；把 v1 與 v4 數字並列算倍數；E1 validation 與 test 並列；§6 直接建議 M1-05 採 LIBMixer 定義；「成功堵住 A1」[事實‧轉述，L174–175 的機制說法我有讀到] | **局部修**：刪推估、拆表、把 Ridge+ 建議改成選項、把「堵住」改成「部分回應」 | 必改 |
| `reports/NLDM 機器學習時序文獻.md` | 見 §2.5 的 B3–B7、B14、B17 | **局部修**摘要段與書目 | 必改 |
| `docs/SELECTED_PAPERS.md` | 取得狀態與路徑過時 | **局部修** | 建議 |
| `docs/literature/READING_PLAN_2026-12-05.md` | 目的中仍列「M3 亮點是否保留」；表格全空 | 填表；目的更新 | 必改（填表） |
| `docs/實驗進度與成果綜合報告_20261115.md`、`docs/簡報包_20261115_給ClaudeWeb.md` | micro R² 欄與論證；以弱 Ridge 為主比較；「下一步」已完成卻未更新 [事實‧轉述] | **標 deprecated（歷史）** | 必改 |
| `docs/報告簡報包_給ClaudeWeb.md`、`docs/報告_講稿_逐頁朗讀版.md`、`docs/報告_train精讀與實驗流程.md` | Exp A v1 的「資料越稀疏 ANN 越好」，與 v2 相反 [事實‧轉述] | **標 deprecated（已作廢）** | 必改 |
| `docs/RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md` | micro R² 欄；v1 [事實‧轉述] | **標 deprecated（歷史）** | 建議 |
| `HANDOFF.md` | 「train micro R²」字樣 [事實‧轉述] | 局部修用語 | 可延後 |
| `docs/CROSS_CELL_VT_RESEARCH_PLAN.md`、`docs/PLAN_v3_CELLTYPE_MERGE_2026-10-06.md`、`docs/PLAN_GLOBAL_ANN_RIDGE_COMPARISON.md`、`docs/GPU_TRAINING_RUNBOOK.md`、`docs/GLOBAL_ANN_RIDGE_RUNBOOK.md`、`LOCAL_GPU_EXECUTION_GUIDE.md` | 我沒有讀內文。[推測] 依檔名與日期屬 v1–v3 | 各自確認後標 deprecated | 可延後 |

另建議（必改）：在專案根目錄放一份「現行口徑一頁表」，列出主軸、範圍、macro 的平均單位、主表四個基準、Tier 定義、確認性比較清單。所有 deprecated 註記都指向它。

**macro 的平均單位也要統一寫明**（必改）：現在至少有四種——以 cell 等權、以 86 個 type 等權（L0→L1 gate）、5 個 type 的算術平均（M0-03r）、「折內 cell 平均 → 折平均 → seed 平均」（M1SUM L3）。主表採用哪一種沒有明文。[EPLAN L136；其餘為事實‧轉述]

---

## 5. 論文章節骨架與各章缺口

| 章 | 建議內容 | 已有材料 | 目前缺的 | 嚴重度 |
|---|---|---|---|---|
| 1 緒論 | 特性化成本；新增 VT 時的預測需求；研究問題與貢獻（P1–P5） | REV §H | 以 E2 為主軸的 RQ 與假設；使用情境；題目定位；「做得好」判準（REV §H-3 尚未由使用者確認） | 必改 |
| 2 背景與相關研究 | NLDM 與 Liberty；ASAP7 與四個 VT 的物理差異；ML 特性化三條路線；跨條件泛化；derating | LITREP、`research_notes/` 四份、63 個 PDF | 8 篇精讀表；Klemme 2021／2022、Amuru、EPiCell 未讀；IEEE Xplore 與 ACM DL 檢索；與 LIBMixer 的新區隔表；§2.5 的書目更正 | 必改 |
| 3 問題定義與評估協定 | 資料範圍；v4 無衝突特徵；E1 與 E2 切分；pin cap 規則；Tier；校準 cell；評分範圍；指標與 macro 定義；統計方法 | EPLAN 共用規範、`E2_calibration_cells.json`、REV §B、§C | macro 平均單位的單一定義；確認性比較清單；「持平」容許差；bootstrap 程式；「照抄 reference 表」這個 Tier 2 下限（REV §C-3，尚無數字） | 必改 |
| 4 方法 | 基準四個；L1 MLP；E2 兩段式重訓；有 reference 的 MLP；調參流程 | `src/plan_v4_train.py`（重訓已實作，[事實‧轉述]）；REV §D | M2-REF 架構；Ridge+ 定義（未決）；調參程式；「調參前」設定是否收斂 | 必改 |
| 5 實驗結果 | E1 健全性檢查；E2 主表（四折 × Tier）；調參前後；消融（VT one-hot、無 pin cap） | M1 基準全部 | **所有 MLP 的 test 結果**；cell 層級區間；逐折圖 | 必改 |
| 6 討論 | 樹模型在 VT 軸失效；SRAM 折為何難；比例法為何強、尾端為何差；ANN 的失敗模式；勝負兩種結局的解讀 | M1RES 的機制描述（多為假說） | V-B11 等驗證結果；ANN 的誤差分解；`vt_ordinal` 等距假設的消融；輸給比例法時的改寫方案 | 建議 |
| 7 有效性威脅 | 見下 | 分散在 REV、LITREP、EPLAN | 沒有成章 | 必改 |
| 8 結論與未來工作 | 單調約束、conformal、OpenSTA、sky130、SPICE 真值 | 舊計畫 | — | 可延後 |
| 附錄 | E3（兩種平均都列）；跨 corner 結論；敏感度；Nangate45 負結果；檢索式；調參對等表 | M1 E3 結果；Exp A v2 | 跨 corner 的數字來源未決（REV §F-8） | 建議 |

**第 7 章應涵蓋的威脅**（必改，逐條都有專案內出處）：

- 建構效度：真值是 `.lib` 而非 SPICE；E1 的 LUT 基準不是真實 NLDM 用法，且看得到約 10% 驗證表的非測試點而 ML 看不到 [事實‧轉述]；只做 delay，不含 transition。
- 內部效度：E2 內層驗證永遠是外插（REV §D-3）；調參預算不對等（MLP 46 組、LightGBM 4 組，REV §D-5）；Tier 3 在 SLVT／SRAM 折其實是同 VT 內跨 cell 遷移（EPLAN L159）；`E2_RVT` 用 LVT 當 reference，與其他三折不同。
- 統計結論效度：4 折；確定性基準每折 2 個相異結果；cell 之間不獨立；P99RE 不穩。
- 外部效度：單一預測性 PDK；4 個 VT 且 SRAM 結構不同；只有 combinational；3 個 corner 共線。

---

## 6. 口試最可能被問的 10 題與建議立場

1. **「VT 不就是 Vth 的離散取樣？LIBMixer 掃功函數不是已經做了？」**
   立場：部分同意。SLVT／LVT／RVT 確實是功函數差異（Clark 2016 §6）。差別在取樣密度與留出方式：LIBMixer 有 41 個功函數值且測試值都在訓練中出現；本研究只有 4 個具名 VT、整個留出。再補一句：SRAM 還拿掉 LDD，不是單純的功函數外插。

2. **「你的 ANN 輸給一個乘法（`vt_ratio`），貢獻在哪？」**
   立場：先承認這是事實（3.47／5.84 對 8.49／13.64 ps），並說明資訊不對等：比例法多用了 reference 表與 4 顆校準 cell。再指出它的尾端誤差並不好（SLVT P99RE 219.6%）。同資訊的比較要等 M2-REF；沒有結果前不要預告會贏。

3. **「題目說取代 NLDM，可是你有比 NLDM 準嗎？」**
   立場：沒有，也不主張。真值是 `.lib`，沒有 SPICE。表存在時查表難以取代（Nangate45 負結果）。本論文處理的是「表不存在」的情境。

4. **「只有 4 折，結論有統計意義嗎？」**
   立場：對 VT 沒有推論。區間只描述 cell 抽樣的不確定性，條件是這 4 個 VT。四折逐一報告；確定性基準每折只有 2 個相異結果，所以不用 seed 標準差。

5. **「為什麼外插的 SLVT 比內插的 RVT 還好預測？」**
   立場：照實說內插／外插的標籤不能預測難度。外插平均是被 SRAM 拉高的。SLVT 的 delay 較小是可能原因之一，這是假說，要看相對誤差。

6. **「實務上誰需要預測一個沒特性化的 VT？Tier 1 有人會用嗎？」**
   立場：Tier 1 是資訊下限，不是實務方案（REV §B-3 已承認）。實務情境是 Tier 2 與 Tier 3。使用情境段落目前還沒寫，口試前必須補。

7. **「新穎性檢索完整嗎？Tang 2025 你讀了嗎？」**
   立場：Tang 是跨 arc、隨機切分，沒有留出 VT。坦白說 IEEE Xplore 與 ACM DL 的精確檢索尚未做，Klemme 2021／2022、Amuru、EPiCell 尚未精讀；口試前必須補完，否則這題守不住。

8. **「基準有沒有被刻意做弱？調參公平嗎？」**
   立場：v1 的 Ridge 確實過弱，已作廢；v4 的 `ridge_log_quad` 與 `lgbm` 是重新做的。調參設定數不對等（46 對 4），要嘛揭露、要嘛補 LightGBM 的搜尋（REV §F-9 未決）。全域或 per-family 的 LightGBM 沒有做，被問到要照實說。

9. **「R² 為什麼只報 macro？個別 cell 是負的怎麼辦？」**
   立場：事先固定一種口徑，避免看結果挑指標（REV §C-4）。主指標是 macro MAE，R² 是輔助。附錄列出 R² < 0 的 cell 數。舊報告的 micro R² 屬於已作廢的 v1。

10. **「老師原本要跨溫度，為什麼沒做？跨 corner 的結論從哪來？」**
    立場：ASAP7 公開 library 只有 3 個 corner，製程、電壓、溫度完全共線，無法分離溫度效應（REV §A-1）。2026-12-13 已與指導教授定案只做跨 VT。跨 corner 目前只有 v1 數字（有 pin cap 洩漏），數字來源尚未決定（REV §F-8），不能放主表。

候補題：舊簡報「資料越稀疏 ANN 越好」為何與現在相反（Exp A v1 的內插基準做錯，已作廢）；`vt_ordinal` 等距假設；為何排除 sequential 與 transition。

---

## 7. Ridge+（M1-05）四個選項的利弊（只列，不選）

| 選項 | 對論文論述的好處 | 對論文論述的風險 |
|---|---|---|
| (i) 高次 PRR | 有 EDA 出處（Klemme 2020；Tang 2025 也以 PRR 為最強底層模型）；實作最簡單 | 仍是無 reference，Tier 2 沒有學習式線性對照；與 `ridge_log_quad` 差異小 |
| (ii) PRR＋PRED | 能填 Tier 2；有「來源預測當特徵」的文獻概念 | Tang 的 PRED 是跨 arc，不是跨 VT（§2.1）。只能稱為改編；定義要自己負責 |
| (iii) LIBMixer 式 reference residual | 對應最常被比的對象；能填 Tier 2；與 M2-REF 的資訊完全對位 | LIBMixer 原文對 Ridge+ 只有一句定義，細節要自己補；做了之後與 LIBMixer 的方法距離更近，區隔只剩協定 |
| (iv) 不做 | 省時間；符合「對照挑幾個即可」 | 若 M2-REF 贏，無法分辨是「MLP」還是「reference 資訊」的功勞，Anti-claim A1 重新打開；M1SUM 的 M1 GO 條件也要改寫 |

無論選哪個，**「照抄 reference 表（k = 1）」這個幾乎免費的下限都該先跑**（REV §C-3 已建議，尚無數字）。沒有它，就無法說明 3.47 ps 之中有多少來自 reference 表、多少來自校準。（必改）

---

## 8. 優先順序

**在跑任何 M2 test 之前（必改）**

1. 把 macro R² 規則、macro 平均單位、確認性比較清單、「持平」容許差寫進計畫文件。
2. 決定「調參前」設定，並確認它是收斂的。
3. MLP 的 run 要存逐 cell 的誤差；實作 cell 與 type 兩種層級的 bootstrap。
4. 跑「照抄 reference 表」下限。

**在動筆寫相關研究之前（必改）**

5. 精讀 §2.4 的第 1–4 項並填 READING_PLAN 比較表；補 IEEE Xplore 與 ACM DL 檢索。
6. 修正 §2.5 的 B1–B5、B7、B8、B14、B17。

**文件整理（必改，半天可完成）**

7. 依 §4 重寫或標註；放一份「現行口徑一頁表」。

**可延後**

8. Wilcoxon 次要檢查、B19、`HANDOFF.md` 用語、未讀的舊 runbook。

---

## 9. 本報告的限制

- PDF 是用 pdftotext 抽的文字，符號與表格有亂碼；Tang、LIBMixer、Clark 我只讀了關鍵段落，不是全文精讀。Klemme 2021／2022、Amuru、EPiCell、Raslan 我沒有讀。
- 標「事實‧轉述」的項目來自兩份消化摘要，未逐一回原文。
- 逐折數字取自 M1RES 表 4.2，沒有與 `summary.json` 逐位比對。
- 沒有讀程式碼，只做了一次 `bootstrap` 關鍵字搜尋。
