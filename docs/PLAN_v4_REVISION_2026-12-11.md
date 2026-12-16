# PLAN v4 修訂計畫（2026-12-11，依指導教授回饋）

> **2026-12-13 更新**：老師已確認範圍，**只有 ASAP7 跨 VT 為必做**，sky130 跨 corner 為選做，跨溫度不再是主軸。以 §H 為準，下方 §A 與 §F-1～3 僅留作紀錄。

> **摘要**：論文主軸由「階層式合併＋sign-off 安全」改為兩組泛化：**跨 VT（E2）**與**跨溫度（新增 ET）**；跨尺寸（E3）降為附錄，跨 corner 只寫成結論與限制。
> 最大的障礙是資料：repo 鎖定的 ASAP7 60 份 lib 只有 FF(0.77 V, 0 °C)、TT(0.70 V, 25 °C)、SS(0.63 V, 100 °C) 三個 corner，溫度與電壓、製程完全混雜，**現有資料無法做真正的跨溫度實驗**。
> 建議先向老師確認「跨溫度」的定義，同時以 sky130 的 16 個公開 corner 做低風險版本，並用 3–5 天的限時試作評估「自己用 SPICE 特性化多溫度」是否可行。選哪條路由使用者決定（§F-1）。
> 跨 VT 沒有 pin cap 洩漏，但有一個新的公平性缺口：M1 基準在 E2 用 3 個 VT 重訓（refit），原基準版本（`cae96c2`）的 MLP 訓練程式只用 2 個 VT；已於 2026-12-13 commit `e1724c6` 補齊兩段式 3-VT 重訓。
> `vt_ratio`（3.47／5.84 ps）遠勝所有無 reference 方法（最佳 8.49／13.64 ps），ANN 若只做無 reference 版本，跨 VT 主表很可能輸。建議新增「有 reference 的 MLP」（含 Tier 2 零樣本版與 Tier 3 校準版）。
> 主表對照組精簡為 4 個；R² 已決定一律用 macro R²；新增一套 GTX 1070 約 18–30 小時（單程序共用快取）可跑完的 MLP 調參方案。
> 本文件只是計畫，沒有改動任何程式、manifest 或凍結檔。M1-05 Ridge+ 的定義仍由使用者讀完文獻後自行決定，本文只列選項。

- 依據：指導教授回饋 5 點（R² 擇一、主軸改跨 VT 與跨溫度、跨 corner 已有結論、線性對照挑幾個即可、要有 ANN 調參）。
- 適用分支：`plan-v4` @ `cae96c2`。
- 配套文件：`docs/review/AGY_VERIFY_PLAN_v4_REVISION_2026-12-11.md`（給 agy 的逐條驗證清單）。
- 本文中「已查證」指我實際讀了 repo 檔案或網頁；「待確認」指尚未查證，不可直接寫進論文。

---

## A. 跨溫度的可行性

### A-1 現有資料（已查證）

| 項目 | 事實 | 來源 |
|---|---|---|
| ASAP7 鎖定的 lib | 60 份 = 5 families × 4 VT × 3 corners，每個 (VT, corner) 各 5 份 | `data/asap7_sources.json` |
| 三個 corner 的條件 | FF：0.77 V、0 °C；TT：0.70 V、25 °C；SS：0.63 V、100 °C；`nom_process` 三者都是 1 | `data/external/asap7/*.lib` 第 56–58 行 |
| 筆電上的 lib | 只有 INVBUF RVT 的 FF/TT/SS 3 份；完整 60 份在桌機 | `data/external/asap7/` |
| sky130 | repo 只有 `sky130_fd_sc_hd__tt_025C_1v80.lib`（1.80 V、25 °C）與 `data/processed/sky130hd_tt.parquet` | `data/external/sky130hd/` |
| v4 特徵 | `corner_ordinal`（FF=0、TT=1、SS=2）；`nom_voltage_v`、`nom_temperature_c` 留在快取但主線不選（三點共線） | `src/plan_v4_features.py` |

結論：在 ASAP7 公開 lib 上，溫度每升高，電壓就同時降低、製程同時變慢，三者只有 3 個點且完全共線。任何模型都無法從這份資料分辨「溫度的效應」。

### A-2 外部事實（網路查證結果）

| 事實 | 狀態 | 來源 |
|---|---|---|
| sky130_fd_sc_hd 的 `timing/` 目錄列出 16 個 corner：`ff_100C_1v65`、`ff_100C_1v95`、`ff_n40C_1v56`、`ff_n40C_1v65`、`ff_n40C_1v76`、`ff_n40C_1v95`(ccsnoise)、`ss_100C_1v40`、`ss_100C_1v60`、`ss_n40C_1v28`、`ss_n40C_1v35`、`ss_n40C_1v40`、`ss_n40C_1v44`、`ss_n40C_1v60`(ccsnoise)、`ss_n40C_1v76`、`tt_025C_1v80`、`tt_100C_1v80` | 已查證（目錄清單，`.lib.json` 檔名） | [skywater-pdk sky130_fd_sc_hd timing](https://foss-eda-tools.googlesource.com/skywater-pdk/libs/sky130_fd_sc_hd/+/refs/heads/main/timing) |
| 上述兩個標 ccsnoise 的 corner（`ff_n40C_1v95`、`ss_n40C_1v60`）檔名僅見 `*_ccsnoise`（`open_pdks`／`volare` 於 `sky130A/libs.ref/sky130_fd_sc_hd/lib/` 產出 14 份 `*.lib` 與 2 份 `*_ccsnoise.lib`；OpenROAD-flow-scripts `flow/platforms/sky130hd/lib/` 僅附 `tt_025C_1v80.lib` 與 `sky130_dummy_io.lib`），但實查原始檔確認兩者為 **NLDM＋CCS noise 超集 Liberty 檔**，內含完整 7×7 NLDM 表（`cell_rise`、`cell_fall`、`rise_transition`、`fall_transition`）與 `ccsn_*`（進入 `liberty-parser` 解析前建議先剔除 `ccsn_*`／`output_current_*` 區段以省記憶體） | 已查證（2026-12-14 實查原始 JSON） | [ff_n40C_1v95_ccsnoise](https://foss-eda-tools.googlesource.com/skywater-pdk/libs/sky130_fd_sc_hd/+/refs/heads/main/cells/inv/sky130_fd_sc_hd__inv_1__ff_n40C_1v95_ccsnoise.lib.json)、[ss_n40C_1v60_ccsnoise](https://foss-eda-tools.googlesource.com/skywater-pdk/libs/sky130_fd_sc_hd/+/refs/heads/main/cells/inv/sky130_fd_sc_hd__inv_1__ss_n40C_1v60_ccsnoise.lib.json)、[ORFS sky130hd lib](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/master/flow/platforms/sky130hd/lib) |
| sky130 全部 16 個 corner 皆有可用 NLDM delay 表；同一 (製程, 電壓) 下有兩個溫度的組合共 **5 組**：tt/1.80 V (25, 100 °C)、ss/1.40 V (−40, 100 °C)、ff/1.65 V (−40, 100 °C)、ss/1.60 V (−40, 100 °C)、ff/1.95 V (−40, 100 °C)（後兩組 −40 °C 側取自上述 `*_ccsnoise.lib` 超集檔） | 已查證（由上列清單與原始檔推得） | 同上 |
| sky130 **沒有**任何 (製程, 電壓) 組合有 3 個以上溫度 | 由上列清單推得 | 同上 |
| GF180MCU 7-track lib（`gf180mcu_fd_sc_mcu7t5v0/liberty/`）共 15 份 `.lib` 檔，涵蓋 1.80／3.30／5.00 V 三電壓域：FF `{125C, n40C} × {1v98, 3v60, 5v50}`（6 份）、SS `{125C, n40C} × {1v62, 3v00, 4v50}`（6 份）、TT `025C × {1v80, 3v30, 5v00}`（3 份），三電壓域一律為「FF／SS 各有 −40 與 125 °C、TT 只有 25 °C」 | 已查證（2026-12-14 完整目錄清單） | [gf180mcu_fd_sc_mcu7t5v0 liberty](https://foss-eda-tools.googlesource.com/globalfoundries-pdk/libs/gf180mcu_fd_sc_mcu7t5v0/+/refs/heads/main/liberty) |
| ASAP7 電晶體模型為官方 `asap7_pdk_r1p7/models/hspice/7nm_{TT,FF,SS}_160803.pm`，採 HSPICE `level = 72` BSIM-CMG 語法；ngspice 須經 OSDI／OpenVAF 改寫模型標頭與語法，不可不改檔直接執行 | 已查證（2026-12-14 官方 repo） | [The-OpenROAD-Project/asap7](https://github.com/The-OpenROAD-Project/asap7)、[asap7_pdk_r1p7 models/hspice](https://github.com/The-OpenROAD-Project/asap7_pdk_r1p7/tree/master/models/hspice) |
| ngspice 附有 BSIM-CMG 模型，有使用者回報嘗試跑 ASAP7 | 只是論壇討論，不是官方相容性聲明 | [ngspice support request 67](https://sourceforge.net/p/ngspice/support-requests/67) |
| 開源 characterizer：CharLib（支援 ngspice、Xyce，README 範例是 osu350）、xcell（Xyce／HSPICE，範例是 sky130） | 已查證工具存在；**沒有找到**任何一個在 ASAP7 上跑成功的紀錄 | [CharLib](https://github.com/stineje/CharLib)、[xcell 論文](https://woset-workshop.github.io/PDFs/2022/9-Manohar-paper.pdf) |
| ASAP7 公開模型檔 `7nm_TT_160803.pm` 設 `tnom = 25` 且含非零溫度參數（`tbgasub=0.000473`、`tbgbsub=636`、`ute=-0.7`、`ua1=0.001032`、`ucste=-0.004775`、`at=0.001`、`ptwgt=0.004`、`tgidl=-0.007`、`igt=2.5`），但 `kt1 = 0`、`kt1l = 0`、`prt = 0`（屬未經矽量測校準之 predictive 零值） | 模型參數已查證；實際 HSPICE 掃溫 delay 與官方 lib 吻合度仍待確認（依 §H 已不影響主線） | [7nm_TT_160803.pm](https://raw.githubusercontent.com/The-OpenROAD-Project/asap7_pdk_r1p7/master/models/hspice/7nm_TT_160803.pm) |
| sky130 的 SPICE 模型可在 ngspice 執行 | 我的認知是開源流程普遍這樣用，但這次沒有查證，標為待確認 | — |

### A-3 選項比較

| 選項 | 做法 | 能主張什麼 | 不能主張什麼 | 成本（粗估） | 風險 |
|---|---|---|---|---|---|
| **(a) ASAP7 自行特性化** | 固定 TT、0.70 V，用 SPICE 掃多個溫度（例如 −40、0、25、50、75、100、125 °C），產生自己的 delay 表 | 同一製程、同一批 cell 的純溫度內插與外插；可與 4 個 VT 交叉 | 數值不等於官方 lib（寄生、量測門檻、工具不同） | 開源工具：2–4 週且可能失敗；若學校有 HSPICE＋商用 characterizer：約 1–2 週 | 高。ngspice＋ASAP7 沒有查到成功的 characterization 先例 |
| **(a′) ASAP7 小規模試作** | 只挑 5–8 個 cell（INV、NAND2、NOR2、AOI21、OAI21 各 1–2 個尺寸）× 4 VT，用自寫的暫態量測腳本直接量 7×7 表 | 同 (a)，但範圍限於少數 cell | 無法代表整個 library | 3–5 天限時；過不了門檻就停 | 中高。先設門檻：重現官方 TT 25 °C 表，誤差中位數在可接受範圍內才繼續 |
| **(b) sky130 公開 lib** | 下載 16 個 corner，沿用現有 parser 與 v4 特徵流程 | 在電壓與溫度部分獨立變動的 PVT 空間中，預測「沒看過的 (P, V, T) 組合」；同一 (P, V) 下由一個溫度推另一個溫度 | 溫度**內插**（每個 (P, V) 只有 2 個溫度）；FinFET 上的結論；與跨 VT 同一製程 | 資料與特徵移植 4–6 天，基準＋MLP 3–4 天 | 低到中。特徵流程（`when`、arc 角色、cell 命名解析）要為 sky130 重新驗證 |
| **(b′) sky130 自行特性化** | 與 (a) 相同，但在 sky130 上做 | 純溫度內插與外插 | FinFET 上的結論 | 1–2 週 | 中。工具鏈比 ASAP7 成熟，但仍待確認 |
| **(c) 只用 ASAP7 三個 corner** | 不新增資料 | 「跨 PVT corner」：三點、共線、留 TT 是內插、留 FF／SS 是兩點外插 | 任何「跨溫度」主張 | 0–2 天（只寫限制） | 無技術風險；但等於沒有回應老師的第 2 點 |
| **(d) GF180MCU** | 與 (b) 類似 | 與 (b) 類似 | 同 (b)（已查證完整 15 corner：FF／SS 各 −40 與 125 °C、TT 僅 25 °C） | 比 (b) 多，因為 repo 沒有任何 GF180 資料 | 中 |

### A-4 我的推薦（選哪條由使用者決定）

1. **先問老師一句話**：回饋第 2 點要跨溫度，第 3 點又說跨 corner 已有結論。ASAP7 的溫度只存在於 corner 之中，兩點放在一起有矛盾。請確認老師是否知道 ASAP7 沒有獨立的溫度資料，以及是否接受換製程或自己跑 SPICE。
2. **問學校有沒有 HSPICE 與商用 characterizer 的授權**。有的話，(a) 的風險從「高」降到「中」，是學術價值最高的路。
3. **預設走 (b)**：成本最低、資料公開、1–2 週內一定有結果。實驗定義見 A-5。
4. **同時做 (a′) 的限時試作**（3–5 天）。通過門檻就把 ASAP7 純溫度實驗升為主結果，(b) 改為跨製程佐證；沒通過就寫成限制，不再投入。
5. 不論選哪條，(c) 的內容都要寫進論文的限制章節。

### A-5 若選 (b)：sky130 跨溫度實驗（暫名 ET）的定義

- **資料**：全部 16 個 corner 的 combinational delay 表皆可用（`ff_n40C_1v95` 與 `ss_n40C_1v60` 取自 `open_pdks`／`volare` `sky130A/libs.ref/sky130_fd_sc_hd/lib/*_ccsnoise.lib`，已確認含完整 7×7 NLDM 表；解析前建議剔除 `ccsn_*`／`output_current_*` 區段以省記憶體）。
- **輸入特徵**：製程（ss／tt／ff 序數）、電壓（V）、溫度（°C）三個連續欄位，加上與 v4 相同的 arc 特徵。不可用 corner ID。
- **切分**：
  - ET-1（主結果，溫度對照）：留出某個 (P, V) 的 100 °C corner，訓練集含同一 (P, V) 的低溫 corner 與其他 (P, V) 的兩個溫度。全部 5 組同 `(P, V)` 溫度對照（`tt/1.80`、`ss/1.40`、`ff/1.65`、`ss/1.60`、`ff/1.95`）皆可用，共 5 折，另加對稱的「留低溫」折。
  - ET-2（附報）：一般的 leave-one-corner-out，16 折，分「內插」（電壓與溫度都被訓練集包住）與「外插」。
- **必須寫明的限制**：25 °C 只出現在 tt／1.80 V；每個 (P, V) 只有 2 個溫度，測的是「把別的 (P, V) 學到的溫度效應搬過來」，不是溫度軸上的內插。
- **資訊分級**：與 E2 相同的三層（見 §B-2），Tier 3 的對應基準是「corner 比例縮放」（用校準 cell 估 k，乘上參考 corner 的表）。
- **pin cap**：留出 corner 的 pin cap 不可當輸入，改用參考 corner 的值（v1 就是在這裡洩漏）。

---

## B. 跨 VT（E2）作為主軸要補的事

### B-1 pin cap 洩漏：v4 的 E2 沒有（已查證程式）

- `src/plan_v4_splits.py::e2_manifests`：每折的 `pin_cap_feature` 是參考 VT 的值（留 RVT 時用 `pin_cap_ref_vt_lvt`，其餘用 `pin_cap_ref_vt`＝RVT 的值）。
- `src/plan_v4_train.py::select_columns`：E2／E4 只加入 manifest 指定的那一欄，並以 assert 禁止 `pin_cap_own` 與 `related_pin_cap_missing`。
- `scripts/plan_v4_m1.py` 第 311–318 行：Ridge 與 LightGBM 也呼叫同一個 `select_columns`，所以 M1 基準同樣沒有洩漏。
- 驗證 VT 不會選到參考 VT（`validation_vt`），避免驗證比測試容易。
- 仍請 agy 以實際快取欄位再核一次（清單 V-B1、V-B2）。

### B-2 新發現：E2 的訓練資料量在基準與 MLP 之間不對等

- M1 的 Ridge 與 LightGBM 在 E2 選完超參數後，會用 train＋validation（3 個 VT）重訓（`refit_train_plus_validation`，runbook 第 41 行）。
- 原基準版（`cae96c2`）的 `src/plan_v4_train.py::run_training` 沒有重訓：驗證 VT 只用來早停，MLP 最終只看過 **2 個 VT**。
- 影響：留 LVT 時，MLP 若剛好拿 SLVT 當驗證，訓練集只剩 RVT＋SRAM，LVT 變成外插；基準卻有 SLVT＋RVT＋SRAM。直接比較對 MLP 不公平，也會讓「內插／外插」的標籤失真。
- 實作定案（依 `EXPERIMENT_PLAN.md` 鎖定規範，已於 2026-12-13 commit `e1724c6` 實作於 `src/plan_v4_train.py`）：MLP 在 E2 採用與 M1 LightGBM（逐 seed 固定 `best_iteration` 重訓）對齊的兩段式重訓——第一段用 2 個訓練 VT 訓練、在該 seed 的驗證 VT 上選出 `best_epoch`；第二段合併全部 3 個訓練 VT，重新估計特徵標準化與 target 變換，以同一個 seed 從頭初始化並訓練剛好 `best_epoch` 個 epoch（不做早停，不讀任何驗證或測試資料）。註：固定 `micro_batch` 下 3-VT 資料量為 2-VT 的 1.5 倍（大 type 更新步數多約 50%），若在 M2-HPO（§D-2）加入 Cosine LR 排程，第二段 `T_max`／總更新步數須與第一段對齊（於 H0 確認）。

### B-3 資訊分級（Tier）的呈現

主表依「推論時多用了哪些資訊」分三欄，同一欄內才比名次：

| Tier | 推論時可用的資訊 | 現有方法 | 建議補的 ANN |
|---|---|---|---|
| 1 無 reference | cell／arc 特徵、`vt_ordinal`、參考 VT 的 pin cap | `ridge_log_quad` 8.49／13.64、`lgbm` 19.23／21.02 | L1 MLP（M2-05，原計畫已有） |
| 2 有 reference、零校準 | 另加同一 cell 在參考 VT 的整張 delay 表 | M1-05 Ridge+（未定）；可加「直接照抄參考 VT 的表」當下限 | **有 reference 的 MLP**（新增，見下） |
| 3 有 reference＋校準 cell | 另加 4 顆校準 cell 在留出 VT 的資料 | `vt_ratio` 3.47／5.84 | **校準版 `M2-REF`**（使用同一批 4 顆校準 cell，與 `vt_ratio` 同 Tier 3 比較，見 §H-3） |

- **為什麼建議新增有 reference 的 MLP**：`vt_ratio` 只用 4 顆 cell 的中位數比值就到 3.47 ps，Tier 1 最好的方法是 8.49 ps。實務上換 VT 時，舊 VT 的 lib 一定在手上，Tier 1 的設定本身就不貼近業界用法。ANN 只做 Tier 1 的話，主軸表格的結論很可能是「輸給一個乘法」。
- 做法選項：以參考 VT 同格點的 delay（或其 log）當輸入，預測比值或殘差。細節與 M1-05 的定義連動，M1-05 選定後，ANN 在同一 Tier 用相同的 reference 資訊。
- 每個 VT 折分開列（SLVT、LVT、RVT、SRAM 四欄），再給內插／外插平均。只有 4 折，平均容易掩蓋單折行為（例如 LightGBM 在 LVT、RVT 兩折 MAE 幾乎相同）。
- 信賴區間用「以 cell 為單位的 paired bootstrap」，不要用 seed 的標準差：E2 的 Ridge／LightGBM 有效 n=2（seed 11／37／71 與 23／53 共用計算）。
- `vt_ordinal` 假設四個 VT 等距（0、1、2、3）。可列為消融：改用由校準 cell 估出的 VT 比值當連續特徵。這屬於 Tier 3 資訊，要標清楚。

### B-4 M1-05 Ridge+ 的選項（不替使用者決定）

| 選項 | 內容 | 優點 | 缺點 |
|---|---|---|---|
| (i) 高次 PRR | 多項式次數 2–5 以驗證集挑選 | 實作簡單、有文獻出處（Klemme 2020） | 仍是無 reference，填不了 Tier 2 |
| (ii) PRR＋PRED | 以參考 VT 的預測當額外特徵（Tang 2025） | 能填 Tier 2 | 要先確認文獻的精確定義 |
| (iii) LIBMixer reference residual | 在 log 域對參考表做殘差回歸 | 直接對應 LIBMixer §4.1.3，是最常被拿來比的對象 | 同上，定義待重讀 |
| (iv) 不做 M1-05 | 依老師「對照挑幾個即可」，Tier 2 只放「照抄參考表」下限 | 省 2–4 天 | Tier 2 沒有學習式的線性對照 |

---

## C. 對照組精簡與 R² 規則

### C-1 主表保留 4 個

| 方法 | 用在 | 保留理由 |
|---|---|---|
| `lut_linear` | E1 | 業界實際做法；E1 1.98 ps |
| `ridge_log_quad` | E1、E2、ET | 線性回歸代表；E2 無 reference 組最強（8.49／13.64） |
| `lgbm` | E1、E2、ET | 表內最強（1.21）；在 E2 失效（19.23），可說明樹模型無法在 VT 軸內插 |
| `vt_ratio` | E2（ET 用對應的 corner 比例縮放） | 有 reference 的業界做法，也是 ANN 最難贏的對手 |

### C-2 移到附錄

- `ridge_log_linear`、`lut_linear_logaxes`：在主線 E1／E2 上分別被 `ridge_log_quad`、`lut_linear` 全面壓過，留作「線性不夠、log 軸內插不好」的佐證（E3 外插因二次交叉項過擬合，`ridge_log_linear` 27.59 ps 略優於 `ridge_log_quad` 29.55 ps，留在 E3 附錄討論）。
- `vt_ratio` 的 3 組敏感度變體。
- 所有 E3 結果（含 `size_ratio`）。E3 附錄表必須同時列「每折等權」與「每 type 等權」兩種平均：前者 lgbm 11.28 < size_ratio 12.81，後者 size_ratio 11.76 < lgbm 15.39，名次相反。

### C-3 是否要跑新的基準

- ASAP7 的 E1／E2：不需要，除了 M1-05（待使用者決定）。
- 建議補一個幾乎免費的「照抄參考 VT 表」（k=1 的 `vt_ratio`）當 Tier 2 下限。
- ET（跨溫度）：主表 4 個方法要在新資料上重跑，程式可沿用。

### C-4 R² 規則（已決定）

- **使用者已決定：R² 一律採用 macro R²**（先對每個 cell 算 R²，再對 cell 等權平均；與 `summary.md` 的 `macro_R2` 欄相同）。所有方法、所有實驗用同一口徑。micro R² 只放附錄或不報。
- 理由：若每個比較各自挑比較好看的那種 R²，等於在看過結果後選指標，數字之間無法互比，也經不起口試委員追問。事先固定一種，結論才站得住。
- 執行細節：
  - 這條規則在 M2 任何 test 結果出來之前寫進 `EXPERIMENT_PLAN.md`（由筆電更新，本次不動）。
  - E2、E3、ET 的 macro R²（與 macro MAE）先在每折內計算，再對折、對 seed 平均，與 M1 `summary` 的做法一致。**L1 MLP（86 個獨立 type 模型）聚合規則**：必須先將全部 86 個 type 的測試預測合併回完整 manifest 測試向量，再透過 `Scopes`（`primary` 163 顆 cell／`all` 167 顆 cell）統一以 `cell_base` 分組呼叫 `micro_macro_metrics_v4` 計算 `macro_R2` 與 `macro_MAE`，**絕不可直接將 86 份單 type `metrics.json` 取平均**（否則會變成 per-type 等權，且未排除 E2 校準 cell 與無 reference 列）。
  - macro R² 在個別 cell 上可能是很大的負值（尤其外插），會拉低平均。附錄列出 R² < 0 的 cell 數，避免讀者誤解。
  - 主要指標仍是 macro MAE；R² 是輔助。

---

## D. M2 MLP 超參數調整方案

### D-1 原則

1. 只看 validation 選超參數；test 每個最終設定只評一次。
2. 「調參前」的設定就是現在的預設值（`hidden_dims=128-128-64`、`lr=1e-3`、`weight_decay=1e-5`、`micro_batch=8192`、`patience=20`、`zscore`），在看任何結果前鎖定。
   > **2026-12-17 擬修訂（待使用者審閱）**：`micro_batch=8192`、`patience=20` 搭配 200 epochs 在 M0-03 判定未收斂（14/15 run 的 `best_epoch` 為 193–200），而 zscore 是在 `epochs=3000`、`patience=150`、`micro_batch=1024`（M0-03r）下選出。建議「調參前」改鎖 M0-03r 整組，並以 `stage1_hit_epoch_cap` 判定收斂，見 `EXPERIMENT_PLAN.md` S3。審閱確認前本條維持原文。
3. 調參只在代表性 type 子集上做，選出的設定套用到全部 86 個 type。子集在調參前鎖定並寫入檔案。

### D-2 搜尋空間

| 超參數 | 範圍 | 備註 |
|---|---|---|
| 隱藏層寬度 | 64、128、256、512 | 每層同寬 |
| 層數 | 2、3、4、5 | |
| 學習率 | 1e-4 到 3e-3（對數均勻） | |
| weight decay | 1e-7 到 1e-3（對數均勻） | |
| batch size | 2048、8192、32768 | |
| dropout | 0、0.05、0.1 | 模型已支援 `dropout` 參數，但 CLI 尚未開放 |
| 損失函數 | MSE、Huber | 需加程式 |
| 學習率排程 | 固定、cosine | 需加程式 |

- target 變換維持 M0-03r 鎖定的 `zscore`，不進搜尋空間。
- 方法：Optuna TPE，前 10 次隨機，之後 TPE，並用 median pruner 提早停掉差的 trial。若不想多裝套件，同樣預算的 random search 也可以。
- 目標：子集各 type 的 validation macro MAE 平均。

### D-3 validation 怎麼切

| 實驗 | 調參用的驗證集 | 是否 nested |
|---|---|---|
| E1 | 現行規則：10% 的表整張當驗證 | 不需要。驗證只用這些表的訓練點，測試點從不參與選擇 |
| E2 | **內層 leave-one-VT-out**：對每個外層折（留出 VT h），在剩下的訓練 VT 中輪流把一個非參考 VT 當成「假的未見 VT」，取內層平均 | 需要，但用輕量版（見 D-4） |
| ET | 與 E2 相同：內層留一個訓練 corner | 同上 |

- E2 絕不可用留出 VT 的任何資料選超參數、選 epoch 或選特徵。
- 需要寫進論文的限制：每個外層折只有 2 個可當內層驗證的 VT，全部 4 個外層折 × 2 個內層驗證 VT ＝ **8 組內層切分中，有 7 組是外插、僅 1 組是內插**（外層留 SRAM、ref＝RVT 時，內層驗證 LVT 由 `{SLVT, RVT}` 訓練，兩側包夾 LVT）。重要的是，兩個外層內插折（LVT、RVT）的內層驗證（SLVT、SRAM）**全為外插**，與測試難度不一致；這會讓選到的超參數偏保守，但不會造成任何測試洩漏。

### D-4 兩階段流程與時間預算

> **2026-12-17 擬修訂（待使用者審閱）**：H1（在 E1 搜尋）的候選已間接看過 E2 留出 VT 的資料，擬改為 E2 內層直接搜 15–20 組、取代 H1＋H2，時間估 5–13 hr，見 `EXPERIMENT_PLAN.md` S14。審閱確認前本節維持原文。

時間以兩個實測值為基準推估：M0-03r 的 15 個 L1 run 共 973.92 s（單 run 32.56–128.00 s）；舊 Global ANN 在 GTX 1070 約 2.8–3.3 s／epoch。**正式開跑前先做 30 分鐘計時試跑校正。**

**工程必要條件（單程序共用快取）**：H0–H4 合計約 **5,164 次** per-type 訓練（含 H4 全部 3,440 次兩段式 E2 重訓）。M2 批次執行腳本（`scripts/plan_v4_m2.py`）必須仿照 `scripts/plan_v4_m1.py`，在單一 Python 程序內共用一份記憶體 `Cache`（`x_mmap`、`y`、`_index.parquet` 與每 seed 的 `split`）連續跑完 86 個 L1 types；若由外部迴圈逐 type 啟動單次 CLI（`plan_v4_train.py --types <T>`），僅重複載入 parquet 與程序啟動即會浪費約 14 小時 I/O（總耗時將膨脹至 35–55 小時）。以下時間估計係以單程序共用 `Cache` 為前提：

| 階段 | 內容 | 外層組數（per-type 訓練次數） | 粗估時間（共用 Cache） |
|---|---|---|---|
| H0 計時試跑 | 預設設定跑 8 個代表 type（E1、E2 各 1 折），確認每 run 時間、VRAM 與排程對齊 | 約 20（160） | 0.5 hr |
| H1 E1 搜尋 | 8 個代表 type、E1 seed 11、40 個 trial | 40（320） | 1.5–3 hr |
| H2 E2 輕量 nested | 取 H1 前 5 名＋預設值共 6 組；4 個外層折 × 2 個內層驗證 VT；同一批代表 type | 48（384） | 2–4 hr |
| H3 最終 E1 | 預設與調參後各跑全部 86 type × 5 seeds | 10（860） | 3–5 hr |
| H4 最終 E2 | 預設與調參後、4 折 × 5 seeds × 86 types，皆含兩段式 3-VT 重訓 | 40（3,440） | 11–18 hr |
| 合計 | | **約 5,164 次 per-type 訓練** | **約 18–30 hr**（以 H0 實測校正；若逐 type 呼叫單次 CLI 則約 35–55 hr） |

- 代表 type 的挑法：每個 family 2 個（1 大 1 中小，共 8 個）。避免只挑 AO／OA 的超大 type（單一 type 最多約 74 萬列），同時**避開僅 1,176 列、靠單表保底驗證的極小 type**（`HB1–4`、`BUFx4f/6f/12f/16f`），「小 type」應挑選各 family 具 2–4 sizes 的中小型主幹閘（例如 `INVBUF` 選 `BUF`/`INV`、`SIMPLE` 選 `NAND2`/`XNOR2`、`AO` 選 `AO21`/`AOI22`、`OA` 選 `OA21`/`OAI22`）。
- H2 每個外層折可以選到不同的設定。論文中列出每折選到哪一組。
- 桌機所有快取與輸出走 `F:\nldm-ann-work\`。

### D-5 論文中怎麼呈現

1. **調參前後對照表**：同一批 seed、同一份 manifest，列「預設」與「調參後」的 test macro MAE、P99RE、macro R²，以及參數量與訓練時間。調參後若沒有改善也照實報。
2. **搜尋過程圖**：trial 編號對 validation MAE；另附前幾名設定的 validation 與 test 對照，證明沒有用 test 選設定。
3. **調參對等表**：

| 方法 | 調了什麼 | 設定數 | 用什麼選 |
|---|---|---|---|
| `ridge_log_*` | α：1e-8 到 1e1 共 10 個 | 10 | validation macro MAE |
| `lgbm` | target（raw／signed_log）× `num_leaves`（63／255），加早停（最多 5000 輪、耐心 100） | 4 | validation macro MAE |
| `vt_ratio` | 無（校準 cell 在看結果前鎖定） | 1 | — |
| MLP | D-2 的空間 | 40＋6 | validation macro MAE |

4. MLP 的設定數明顯多於 LightGBM。兩種處理方式擇一（使用者決定，§F-9）：照實揭露差異；或給 LightGBM 補一次約 20–40 個 trial 的 random search（CPU，估 4–8 hr）。E2 上 LightGBM 的問題出在 `vt_ordinal` 無法內插，調參大概救不回來，但補跑後「調參對等」這句話才說得出口。
5. agy 先前「M2 MLP 會落在 0.8–1.3 ps」的預估沒有根據，本計畫不引用、不設為門檻。

---

## E. 里程碑重排

### E-1 各項目的處置

| 項目 | 原定位 | 新處置 | 說明 |
|---|---|---|---|
| M0-01~04、M1-01~04 | 完成 | **沿用** | E1／E2 的 manifests、特徵快取、基準結果都直接可用 |
| M1-05 Ridge+ | BLOCKED | **待使用者決定**（§B-4） | 不阻擋 M2 的 Tier 1 |
| M2-02 L1 E1 | 主線 | **保留**，加調參前後 | |
| M2-05 L1 E2 | 主線 | **保留，升為主軸** | 先補 3-VT 重訓 |
| 新增 M2-HPO | — | **新增** | §D |
| 新增 M2-REF | — | **新增（建議）** | 有 reference 的 MLP，Tier 2／3 |
| 新增 ET 軌 | — | **新增** | 跨溫度，路線待決（§A） |
| M2-07 VT one-hot、M2-08 無 pin cap | 必跑 | **保留但縮減**為 1–3 seeds、放附錄 | 便宜，能回答口試問題 |
| M2-03／06 L2、M2-04 容量 | 主線 | **降級**：L2 只在 E1＋E2 跑 3 seeds 當對照；M2-04 併入調參（寬度／深度已在搜尋空間） | 合併粒度不再是主軸 |
| M2-01 L0 與 L0→L1 gate | 主線 | **降級為附錄**，gate 改成描述性比較 | 待使用者決定是否保留 |
| M2-09 E3 MLP | 主線 | **降為附錄**：L1、調參後設定、1–3 seeds；或完全不跑 MLP，只放 M1 結果 | 待使用者決定 |
| M3-01~06（單調約束、conformal） | 亮點 | **降為選做／未來工作** | 老師沒提；M3-01（只量違反率、不需訓練）可便宜保留 |
| M4-01／02 OpenSTA | 收尾 | **降為選做的應用示範**，排在兩個主軸之後 | 環境已建好，若時間夠可做最小版 |
| M4-03 圖表重建 | 必跑 | **保留** | |
| M4-04 第二顆電路 | 選做 | **刪除** | |
| APP-01 E4 | 附錄 | **改為「跨 corner 結論」的依據** | 見 E-3 |
| APP-02 L3 | 附錄 | **刪除** | |

### E-2 新的優先順序與粗估工時

| 順序 | 工作 | 誰做 | 粗估 |
|---|---|---|---|
| 0 | 使用者決策（§F）；agy 驗證本計畫 | 使用者、agy | 1–2 天 |
| 1 | 更新 `EXPERIMENT_PLAN.md`／`EXPERIMENT_TRACKER.md`／`RESEARCH_CONTRACT.md`（主軸、R² 規則、Tier） | 筆電 | 0.5 天 |
| 2 | 訓練程式補：E2 重訓、調參入口、dropout／Huber／排程；測試；手冊 | 筆電＋agy | 2–3 天 |
| 3 | H0–H4：E1＋E2 的預設與調參後結果 | 桌機 | GPU 18–30 hr（單程序共用快取，約 2–3 天） |
| 4 | M2-REF（有 reference 的 MLP）與 M1-05（若做） | 筆電＋桌機 | 3–5 天 |
| 5 | ET 資料與基準（路線 (b)：下載、解析、特徵驗證、manifests、4 個基準） | 筆電＋桌機 | 5–7 天 |
| 6 | ET 的 MLP（含輕量 nested 調參） | 桌機 | GPU 8–15 hr |
| 7 | 縮減版消融（M2-07／08、L2 對照）與 E3 附錄 | 桌機 | GPU 6–12 hr |
| 8 | 跨 corner 結論段落、圖表重建、失敗模式分析 | 筆電 | 3–4 天 |
| 選做 | (a′) SPICE 限時試作；M3-01；M4 最小版 | — | 各 3–5 天 |

不含選做項目，總計約 4–5 週。

### E-3 跨 corner 只寫結論，但要注意數字來源

- 現有跨 corner 數字來自舊 v1（unseen-corner macro MAE 25.63 ps、macro R² 0.8265，3 個 corner × 5 seeds）。
- v1 在留出 corner 時直接輸入了該 corner 自身的 `related_pin_cap_ff`（推論時不可得之違規特徵），且同時存在 95.46% 特徵衝突、混評 delay 與 transition，以及 5 個 seed 共用同一測試集等問題。在僅 3 個共線 corner（FF／TT／SS）的外推情境下，測試時輸入未見分布的 `pin_cap_own` 所引發的 covariate shift，在未做消融前無法斷言其方向必然偏樂觀；因此 v1 數字僅作歷史背景動機，不放進主表。跨 corner 泛化受限的核心依據，是「ASAP7 只有 3 個 corner 且 P／V／T 完全共線（$n=3$ 自由度不足）」此一與模型無關的資料結構事實。
- 兩個選項（使用者決定，§F-8）：
  - 直接引用 v1 數字作為歷史背景，並在同一段明寫推論不可得特徵、95.46% 特徵衝突與 $n=3$ 共線限制。
  - 用 v4 流程補跑無洩漏的 E4（manifests 已存在，留 FF／SS 用 `pin_cap_ref_tt`、留 TT 無 pin cap——若補跑建議為留 TT 折改給 `pin_cap_ref_ff` 或三折統一無 pin cap 以維持特徵維度與可比性；只跑 `ridge_log_quad` 與 L1 MLP、1–3 seeds）。這是修正數字，不是延伸研究，估 GPU 2–4 hr。

### E-4 E3 改為附錄後可直接沿用的東西

- E3 manifests（目錄內共 120 份，主線用其中 17 個 type 的 76 份）、M1 的 E3 全部結果（`ridge_log_linear`、`ridge_log_quad`、`lgbm`、`size_ratio`）與已存的預測檔。
- 已有的分析結論：`drive_strength` 以線性輸入使外插發散；fold 數被 INV／CKINVDC／BUF 主導，平均方式會翻轉名次。這兩點可直接寫成附錄的討論。
- 不需要為 E3 再跑任何基準。

---

## F. 需要使用者決定的事項

| # | 決策 | 選項 | 我的建議 |
|---|---|---|---|
| 1 | 跨溫度走哪條路 | (a) ASAP7 自行特性化／(a′) 限時試作／(b) sky130 公開 lib／(b′) sky130 自行特性化／(c) 只寫限制／(d) GF180 | (b) 為底，加 (a′) 限時試作；先問老師 |
| 2 | 向老師確認「跨溫度」的意思，以及是否接受換製程 | — | 開工前先問 |
| 3 | 學校是否有 HSPICE 與商用 characterizer 授權 | — | 有的話 (a) 值得做 |
| 4 | M1-05 Ridge+ 定義 | §B-4 四個選項 | 不建議，由你讀完文獻決定 |
| 5 | 是否新增有 reference 的 MLP（M2-REF） | 做／不做 | 做。否則 E2 主表很可能輸給 `vt_ratio` |
| 6 | L0、L2 的去留 | L1 為主、L2 當對照、L0 進附錄／維持原計畫 | 前者 |
| 7 | M3、M4 的去留 | 全部降為選做／保留 M3-01 與 M4 最小版／維持原計畫 | 降為選做，主軸完成後再看時間 |
| 8 | 跨 corner 數字來源 | 引用 v1 並註明洩漏／補跑無洩漏 E4 | 補跑，成本很低 |
| 9 | LightGBM 是否補調參 | 只揭露設定數差異／補 random search | 補，約 4–8 hr CPU |
| 10 | E3 附錄要不要跑 MLP | 只放 M1 結果／L1 跑 1–3 seeds | L1 跑 1 seed |
| 11 | 調參工具 | Optuna TPE／random search | Optuna；不想裝套件就 random |
| 12 | ET 的 Tier 3 是否做 corner 比例縮放基準 | 做／不做 | 做，與 E2 結構對稱 |

**已決定（不再列為待決）**：R² 一律採用 macro R²，所有方法與實驗同一口徑（§C-4）。

---

## G. 補充（2026-12-12）：遷移到 sky130 的工作量評估

狀態：**與指導教授討論中，尚未決定採用**。本節只記錄評估結果。

### G-1 為什麼考慮 sky130

| | ASAP7 | sky130 `fd_sc_hd` |
|---|---|---|
| PVT corner 數 | 3 | 16（§A-2 已查證：全部 16 個皆含完整 7×7 NLDM 表，其中 2 個取自 `*_ccsnoise.lib` 超集檔） |
| 溫度值 | 0／25／100 °C，各一次 | −40／25／100 °C |
| 電壓與溫度、製程 | 完全共線 | 不共線，可把 P、V、T 當連續特徵 |
| VT 種類 | SLVT／LVT／RVT／SRAM | 單一 VT，**做不了跨 VT** |

若採用：跨 VT 留在 ASAP7（E2），跨溫度（及可能的跨電壓）改用 sky130，兩組泛化分屬兩個製程。同一 (P, V) 最多 2 個溫度，只能主張溫度外推、不能主張溫度內插；電壓點較多（如 ss −40 °C 有 1.28–1.76 V 多點），跨電壓反而可以做內插。

### G-2 可直接沿用

- `src/data_loader.py` 已支援 sky130（repo 已有 `data/processed/sky130hd_tt.parquet`），單位自動換算（sky130 為 ns／pF）；但 `_infer_corner` 會把 16 個 corner 壓縮為 `FF/TT/SS`，多 corner 遷移時須修改（見 §G-3）。
- `nom_process`／`nom_voltage`／`nom_temperature` 已在抽取時保留。
- sky130 同樣有 `when` 條件 arc，W1 的衝突消除方式適用。
- LUT／Ridge／LightGBM／MLP 訓練與 `plan_v4_metrics` 只吃特徵矩陣，與製程無關。

### G-3 需修改或獨立實作（皆為寫死 ASAP7 之處；嚴守不動凍結檔）

> **凍結檔規則**：`src/features.py`（第 14、32、48、57、65 行寫死 ASAP7 drive／VT／process 解析）屬於規則 0 的 **6 個凍結檔**之一（受 `test_frozen_sources_and_baseline_untouched` 保護），**絕對不可修改**；sky130 必須另建獨立前處理 adapter。

| 項目 | 位置 | 寫死內容與差異 | 工作量 |
|---|---|---|---|
| cell 名稱與尺寸（不動凍結檔） | 獨立 sky130 adapter（**不動凍結檔 `src/features.py:14, 32, 48, 57, 65`**）；另見 `src/plan_v4_data.py:27-55, 133`、`scripts/plan_v4_w2.py:135` | `sky130_fd_sc_hd__nand2_1`，尺寸為 `_1`／`_2`／`_4`；`plan_v4_data.py` 寫死 `asap7sc7p5t_` family 與 `_ASAP7_75t` cell 解析，`plan_v4_w2.py:135` 寫死 `.replace("_ASAP7_75t", "")`；一個 corner 一個檔、428 cells 混在一起，改依 cell 名稱分類 | 小–中 |
| 多 corner ID 保留 | `src/data_loader.py:52-60`（`_infer_corner`） | 現況將 16 個 sky130 corner 壓縮為 `FF`/`TT`/`SS` 三字串，導致 `TABLE_KEY` 跨不同 `(V, T)` 全面衝突；必須改保留完整 corner ID（如 `ss_n40C_1v40`） | 小 |
| VT 與 corner 列舉 | `src/plan_v4_data.py:18-19`、`src/plan_v4_features.py:56-60`、`src/cell_type_catalog.py:30, 60` | 寫死 `VT_ORDER`（4 個 VT）、`CORNER_ORDER`（3 個 corner）與 `row.n_vt != len(VT_ORDER)`，遇到單一 VT 或 16 corner 會直接報錯 | 小 |
| 訓練器欄位選擇 | `src/plan_v4_train.py:86, 112, 126`（`select_columns`） | 寫死 `exp in ("E1".."E4")`、`assert not (col_set & pvt_group)`（會直接擋掉連續 P／V／T 特徵）以及 `assert "vt_ordinal" in col_set` | 小 |
| 邏輯函數解析與腳位上限 | `src/arc_features.py:28, 33, 36-67`（`parse_sop`、`_PIN_RE`、`MAX_PINS = 9`） | sky130 用 `&`／`\|`／`^`，pin 有 `A_N`、`CIN`、`S0`；需排除 `!VPWR` 類電源函數，並檢查或放寬 `MAX_PINS = 9` 上限 | 中（最易出錯） |
| cell 範圍 | 新增排除清單 | 排除 flip-flop、latch、`lpflow_*`、decap、tap、三態 `ebufn`、clock gate | 小 |
| 表格尺寸與 W1 單調性檢查（已查證） | **已確認無寫死**：E1 遮罩（`src/plan_v4_splits.py:38-50`）與 Delaunay LUT（`src/plan_v4_baselines.py:91-155`）皆動態依表點數計算；**有寫死**：W1 呼叫之 `src/constraint_check.py:20-31, 61-81` | `constraint_check.py::tables_as_cube`（第 20–31 行）寫死全庫單一矩形網格 `len(shapes) != 1`（另第 61–81 行寫死 `CORNER_ORDER`/`VT_ORDER`）；7×7 與 8 點表並存時須改為依表形狀分組或逐表檢查 | 小 |
| 切分與 L0 抽樣 | `src/plan_v4_splits.py:107-139`（`l0_table_sample`）與由 E4 改寫跨 corner／跨溫度切分 | `l0_table_sample` 寫死 `4 VT × 3 corner × 2 = 24` 組合；跨 corner 切分須依完整 `(P, V, T)` 留出 | 中 |
| pin cap 參考值 | `src/plan_v4_features.py`（`reference_pin_caps`） | 改用參考 corner 的 pin cap，避免洩漏 | 小 |
| 資料雜湊／凍結／preflight | `data/asap7_nldm.reference.json` 寫死 | 新增 sky130 參考 JSON（不覆寫 ASAP7 參考檔） | 小 |

### G-4 工作量估計

筆電寫程式約 1–1.5 週；加上 agy 審查與桌機執行，總計約 2 週。資料量應小於 ASAP7（16 corners × 428 cells），GTX 1070 可負擔。此估計來自閱讀程式碼，未實跑；若採用，先做半天可行性測試：以現有 `tt_025C_1v80.lib` 跑一遍 v4 資料流程，列出所有出錯點，不動任何 ASAP7 凍結檔。

### G-5 待確認與已結案事項

- 指導教授是否接受跨 VT（ASAP7）與跨溫度（sky130）分屬兩個製程（已於 §H 結案：sky130 改為選做「跨 corner」）。
- 16 個 corner 的 NLDM `.lib` 取得來源與 ccsnoise 內容（**已查證 2026-12-14**）：`open_pdks`／`volare` `sky130A/libs.ref/sky130_fd_sc_hd/lib/` 提供 14 份 `*.lib` 與 2 份 `*_ccsnoise.lib`，實查原始檔確認兩個 `*_ccsnoise` 皆含完整 7×7 NLDM delay 表（建議解析前先剔除 `ccsn_*`／`output_current_*` 區段以省記憶體；ORFS 僅附 `tt_025C_1v80.lib`）。

---

## H. 範圍定案（2026-12-13，指導教授回覆）

> 老師原話大意：不強求全部做完；**ASAP7 跨 VT 做得好，論文份量就夠**；有時間再做 sky130 的跨 corner。

### H-1 對本計畫的影響

| 項目 | 原處置 | 定案後 |
|---|---|---|
| E2 跨 VT（ASAP7） | 兩主軸之一 | **唯一必做主軸** |
| ET 跨溫度 | 新增主軸 | **取消為必做**；併入 sky130 選做 |
| sky130 | 跨溫度候選 | **選做**，題目改為「跨 corner」（16 corner，對照 ASAP7 只有 3 corner 的結論） |
| E1 | 主線 | 保留，作為 E2 的基礎與健全性檢查 |
| E3、跨 corner（ASAP7） | 附錄／結論 | 不變 |
| §F-1～3（跨溫度路線、SPICE、授權） | 待決 | **解除**，不需再決定 |
| §F-12（ET corner 比例基準） | 待決 | 移到 sky130 選做時再議 |

### H-2 新的優先順序（主線）

| 順序 | 工作 | 粗估 |
|---|---|---|
| 1 | 訓練程式補 E2 3-VT 重訓、接上 `apply_type_validation_floor`；測試與手冊（已於 `e1724c6` 實作） | 2–3 天 |
| 2 | E1＋E2 的預設 L1 MLP（先確認無 reference 版本的位置） | GPU 約 1 天 |
| 3 | M2-REF：有 reference 的 MLP（Tier 2 零樣本版＋Tier 3 4-校準-cell 版，分別同 Tier 比較） | 3–5 天 |
| 4 | 調參（§D），以 E2 為主、E1 為輔 | GPU 18–30 hr（單程序共用快取） |
| 5 | 縮減版消融（M2-07／08）、E3 附錄、跨 corner 結論、圖表 | 4–6 天 |
| 選做 | sky130 跨 corner（工作量見 §G，約 2 週） | — |

主線約 2.5–3.5 週。

### H-3 「跨 VT 做得好」需要事先定義（建議，由使用者決定）

`vt_ratio` 已有 3.47／5.84 ps（內插／外插），屬於 **Tier 3**（參考 VT 表＋4 顆校準 cell 在留出 VT 的資料）；而零樣本 `M2-REF` 屬於 **Tier 2**（僅參考 VT 表，零留出 VT 樣本）。比較必須嚴守同 Tier 對齊，避免把 Tier 2 直接拿去與 Tier 3 決戰。建議在跑之前先寫下判準，避免事後挑數字：

- **Tier 1（無 reference）**：無 reference 的 MLP 勝過 `ridge_log_quad`（8.49／13.64 ps）與 `lgbm`（19.23／21.02 ps）。
- **Tier 2（有 reference、零留出 VT 樣本）**：零樣本 `M2-REF` 與同 Tier 2 的 `k=1` 照抄參考表下限（以及 M1-05 Ridge+，若有跑）比較。
- **Tier 3（有 reference＋4 顆校準 cell）**：納入使用同一批 4 顆校準 cell（評分同樣排除於 163 顆 `primary` cell 之外）的校準版 `M2-REF`，與同為 Tier 3 的 `vt_ratio`（3.47／5.84 ps）正面同 Tier 比較，至少在外插 fold（SLVT／SRAM）持平或更好。
- 調參前後都報，呈現「調參帶來的改善」。
- 若同 Tier 3 校準版 `M2-REF` 仍輸 `vt_ratio`，論文改寫為「ANN 在無 reference／無校準（Tier 1–2）時的價值＋與比例法在複雜拓樸／尾端誤差上的互補」，不硬拗。

---

## 未能查證的部分

- ASAP7 公開 SPICE 模型檔（已查證官方 `asap7_pdk_r1p7/models/hspice/7nm_{TT,FF,SS}_160803.pm` 為 HSPICE `level = 72` BSIM-CMG，不可不改檔直跑 ngspice；模型設 `tnom = 25` 並含非零 `tbgasub`/`tbgbsub`/`ute`/`ua1`/`ucste`/`at`/`ptwgt`/`tgidl`/`igt`，但 `kt1 = 0`、`kt1l = 0`、`prt = 0`）改 `.TEMP` 後實測 HSPICE delay 與官方 lib 之吻合度，以及 `2016_Clark_ASAP7.pdf` 原文核對（§H 已取消跨溫度必做，不影響主線）。
- 開源 characterizer 在 ASAP7 上是否有人成功跑過（沒有查到）。
- sky130 SPICE 模型搭配開源 characterizer 的實際可行性。
- D-4 的時間預算（單程序共用 Cache 約 18–30 hr）是由兩個實測值外推，寬網路與 3-VT 重訓的實際時間要以 H0 試跑為準。
- 桌機上的完整資料在原計畫撰寫時未直接讀到；row 數、最大 type 大小等數字已於 2026-12-14 桌機驗證確認（最大 type `AO333`/`OA333` 各 740,880 列）。
