# Experiment Plan：階層式模型合併與 Sign-off 安全的 NLDM Delay 預測

**Problem**：標準元件庫（standard cell library）的 NLDM timing characterization 需針對每個 cell、drive strength、VT 與 PVT corner 產生大量 7×7 delay tables（ASAP7 combinational 主線即達 122,020 張 tables / 5,978,980 rows）。單表 MLP（per-table L0）因 49 點樣本過少已證實劣於 bilinear LUT（Nangate45 負結果）；而現有跨條件模型（如 LIBMixer）依賴同 cell 的 reference library、未分析合併粒度與負遷移、未保證物理單調性，且僅提供點預測而缺乏 sign-off 安全邊界。

**Thesis statement**：在補齊 arc-level 狀態特徵（`when`、`related_pin`、`timing_sense`）消除 95.46% 特徵衝突後，將 ASAP7 combinational NLDM delay model 階層式合併為 per-function-type（L1）與 per-family（L2），並結合經 golden 驗證的硬性物理約束與 group-disjoint conformal early/late 區間，能在大幅縮減模型數的同時維持 non-inferior 精度、實現跨 VT/size 泛化，並在 OpenSTA path-level 驗證中提供無物理違例且可量化悲觀代價的 sign-off 安全邊界。

**Date**：2026-12-03（依據 `PLAN_v4_HIERARCHICAL_MERGE_SIGNOFF.md` v4.2、`RESEARCH_CONTRACT.md`、`LITERATURE_NOTES.md`、`HANDOFF.md` 與 `RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md` 彙整）

---

## 2026-12-17 專班範圍與時程（使用者確認；凌駕下方 S1–S15 中較重的部分）

使用者為專班碩士，要求實驗 4–5 個月內收斂、再留 4 個月寫作與口試。**嚴謹度以專班論文為準**，下方 S5（cell 層 bootstrap＋Holm）、S12–S14（REF-T3 巢狀、REF-T2、15–20 組 HPO）降為**選做**，不阻擋主線。仍須保持：無資料洩漏、留出 VT 未被偷看、對手公平、結果可重現。

**核心範圍**：ASAP7 跨 VT（E2；內插 LVT／RVT、外插 SLVT／SRAM）。對手 5 個：L1 MLP、`vt_ratio`、`ridge_log_quad`、Ridge+（LIBMixer 式，S15）、`k=1` 照抄 reference。輔助：E1 一次。統計：逐折 macro MAE、P99RE、5 seeds 的 mean ± SD，不做假設檢定。已鎖定：δ=10%、逐 seed refit、MLP 存測試預測、HPO 不經 E1 預篩。

**不做／選做**：E3、Block 3–5（物理約束、Conformal、OpenSTA 驗證）、sky130、L0／L2、REF-T2、M1-07 oracle、完整巢狀 HPO。

**2026-12-22 修訂（使用者同意）**：REF-T3（S12，與 `vt_ratio` 同樣使用 reference 表與 4 顆校準 cell 的 L1 MLP）由選做改為**必做**，排在 M2-05 之後，採預設設定。理由：5 個核心對手中只有 L1 MLP 沒有 reference 表，缺少同資訊的比較，S6 的 δ 與 S10 也沒有對應實驗。執行細節見 `NEXT_STEPS_2026-12-22.md`。

**Ridge+（M1-05）縮小版**：只跑 E2，Tier 2（有 reference、零校準），CPU 確定性不需 seed；做法依 LIBMixer（log 正規化＋reference 殘差）；實作前先對照 PDF 公式；reference 用 RVT（RVT 被留出時用 LVT）；範圍同 `vt_ratio`（primary 163 cells）。備援：若對照後過於複雜，退回只放 `k=1` 與 `ridge_log_quad`，論文說明 LIBMixer 式 Ridge+ 列未來工作。預估 1～1.5 週。

| 月份 | 內容 | 驗收 |
|---|---|---|
| 1（2026-12 底～2027-01） | 處理 agy 驗證結果；M1-06；M1-05 Ridge+；M2-00；H0 計時試跑（含最大 type） | 基準表齊全，MLP 可同口徑比較 |
| 2（01～02） | M2-02、M2-05：L1 MLP 預設設定，E1＋E2，5 seeds | 第一版主表 |
| 3（02～03） | M2-10 小規模 HPO（5～8 組，E2 內層選） | **關卡**：MLP 對 `vt_ratio` 結果出來；沒贏就依 S10 敘事誠實寫成「在什麼條件下贏、輸」，不延長實驗 |
| 4（03～04） | M5-01 分析：family／corner／內插外插／最差 type | 圖表與結論素材 |
| 5（04～05） | 緩衝與重跑；M5-02 凍結結果與程式（git tag） | 結果凍結 |
| 6–9（05～09） | 論文寫作、口試簡報、老師審稿 | 定稿與口試 |

風險：桌機 GPU 時間（H0 後確認）；題目措辭與 Block 3–5 降級最好在第 1 個月底與老師確認。

### 全程時程（2026-12-17 估計，今天起約 9 個月，目標口試約 2027-09）

以下為估計、非保證；假設專班在職、每週約 15–20 小時。學校的口試申請、論文繳交與口委排程截止日**尚未確認，須由使用者查**，據此倒推是否需要 9 個月。

| 工作 | 所需時間 | 時段 | 備註 |
|---|---|---|---|
| 文獻整理 | 約 3–4 週工時 | 2026-12～2027-02，與實驗並行 | 讀 Tang、LIBMixer、Klemme 等；寫成相關研究章草稿 |
| 數據產出（基準＋MLP） | 約 2.5–3 個月 | 2026-12 底～2027-03 | M1-06、M1-05、M2-00、M2-02、M2-05（5 seeds） |
| 模型微調 | 約 3–4 週 | 2027-02～03 | M2-10，5–8 組；改善 <2% 沿用預設 |
| 分析與出圖 | 約 3–4 週 | 2027-03～04 | M5-01 |
| 緩衝與凍結 | 約 4–6 週 | 2027-04～05 | M5-02，打 git tag；之後不改數字 |
| 論文撰寫 | 約 3–3.5 個月 | 方法與相關研究章 2027-02 起邊跑邊寫；主體 2027-05～08 | 結果章等凍結後定稿 |
| 老師審稿與修改 | 約 3–4 週，分批 | 2027-06～08 | 每章寫完就送，不要最後一次送 |
| 口試簡報與準備 | 約 3–4 週 | 2027-08～09 | 含模擬口試 |
| 口試 | — | 約 2027-09 | 依學校行事曆 |

**每月檢查點**
- 2027-01 底：M1 基準齊全；H0 計時完成；與老師確認題目措辭、範圍（Block 3–5 降級）；確認學校口試截止日。
- 2027-02 底：MLP 第一版 E1＋E2 主表；相關研究章初稿。
- 2027-03 底：**關卡**：MLP 對 `vt_ratio` 的結果；沒贏就改走誠實敘事（S10），不延長實驗；調參完成。可在此評估是否補 sky130 跨 corner 當第二個資料點（選做，先只跑 `k=1` 與 `ridge_log_quad` 看潛力）。
- 2027-04 底：分析圖表完成。
- 2027-05 底：結果與程式凍結。
- 2027-06～08：結果章、討論、結論；每章送老師。
- 2027-08 底：論文定稿送審；簡報初稿。

**會拉長時程的風險**：GPU 時間（H0 前未知）；MLP 未贏 `vt_ratio`（寫作多 1–2 週）；老師意見太晚；每週工時低於假設（比例拉長）。

---

## 2026-12-17 規格修訂（擬定；其中較重的項目已被上方專班範圍降為選做）

> 來源：2026-12-16 Opus 摘要＋Fable 三份唯讀審查（`docs/review/FABLE_REVIEW_E2_DESIGN_2026-12-16.md`、`FABLE_REVIEW_CODE_METRICS_2026-12-16.md`、`FABLE_REVIEW_THESIS_STATS_LIT_2026-12-16.md`）。以下規格都在任何 M2 結果產生之前寫下；**使用者審閱 diff 並確認後才算鎖定**，確認前不得據以跑 M2 的正式結果。
>
> **本檔下方的 Claim Map、Storyline、Block 3–5（硬約束、conformal、OpenSTA）仍是 2026-12-03 版**。2026-12-13 老師定案後，優先序以 `PLAN_v4_REVISION_2026-12-11.md` §H 為準（ASAP7 跨 VT 為唯一必做主軸）。Block 3–5 是否仍列 MUST-RUN、C1 的主張措辭是否改以 E2 為主軸，**尚未決定**，待使用者與老師確認，本次不改。

| # | 規格 | 內容 | 取代／補充 | 狀態 |
|---|---|---|---|---|
| S1 | macro 的平均單位 | 一律以 `cell_base` 等權；E2 主表 scope 為 `primary`（163 cells、reference 有對應的列），`all`（167 cells）另報。L1 由 86 個 type 的測試預測合併回完整測試向量後再算（REV §C-4 聚合規則）。E2 先在「同一驗證 VT 的 seeds」內平均，再對兩個驗證 VT **等權**，再對同 regime 的 folds 平均；四折分列，內插／外插再各給平均。type 等權只放穩健性附表。 | 補充共用規範；M1 `summarize` 的 3:2 加權保留，另附等權表（`summarize_e2_equal_valvt`） | 擬定 |
| S2 | E2 的 SD 意義 | E2 表中 `macro_MAE_sd` 是兩個驗證 VT 結果之間的差異，不是 seed 變異；不得與 MLP 的 seed SD 並列比較。 | 補充 M1 summary | 擬定（summary 已加註） |
| S3 | 「調參前」預設設定 | 鎖定 M0-03r 收斂組：`hidden_dims=128-128-64`、`lr=1e-3`、`weight_decay=1e-5`、`epochs=3000`、`patience=150`、`micro_batch=1024`、`zscore`。收斂規則：stage 1 必須提前停止（`epochs_run < epochs`）；`stage1_hit_epoch_cap=true` 的 run 不得當作收斂結果報告。對照表分兩欄：「訓練量」與「超參數」。**H0 計時試跑必須包含最大的 type（約 74 萬列）與兩段式 refit**，據此重估 REV §D-4 的總時數；M0-03r 的 15 個 run（單 run 32.56–128 s）只是小 type，不代表大 type。 | 取代 REV §D-1 第 2 點的 `micro_batch=8192`、`patience=20`（該組在 M0-03 判定未收斂：14/15 run 的 best_epoch 為 193–200） | 擬定 |
| S4 | Tier 命名 | Tier 1 稱「推論時不輸入 reference 表」（同 cell 在其他訓練 VT 的表仍在訓練集內，不是「沒看過 cell」）。M2-REF 事前拆為 `REF-T2`（零校準）與 `REF-T3`（同 4 顆校準 cell）；REF-T2 只與 Tier 2 對手比（`k=1` 照抄 reference 為下限；M1-05 Ridge+，LIBMixer 式，見 S15，也在此），REF-T3 與 `vt_ratio` 比。 | 補充 REV §B-3、§H-3 | 擬定 |
| S5 | 推論單位與區間 | E2 只有 4 個 VT 折（內插、外插各 2 折），**逐折只描述**，不對 VT 做推論。確認性比較以「內插（LVT＋RVT）」「外插（SLVT＋SRAM）」為單位：同 regime 兩折**先在每顆 `cell_base` 內取平均**，抽樣單位維持 n=163 顆 cell（不得把兩折拼成 326 筆抽樣），再做以 `cell_base` 為單位的配對 bootstrap，並以 Holm 校正；4 折逐折區間列為描述性明細。事先宣告 6 個確認性比較（內插、外插各 3 個）：(1) Tier 1：L1 MLP 對 `ridge_log_quad`；(2) Tier 2：REF-T2 對 Ridge+（S15，最強的 Tier 2 學習式對手；`k=1` 照抄為下限，只作描述性報告）；(3) Tier 3：REF-T3 對 `vt_ratio`。若依 S13 不跑 REF-T2，則收斂為 Tier 1 與 Tier 3 共 4 組。其餘比較一律標為探索性。 | **取代** Block 2 Statistics 的 seed×fold 配對 t-CI；採納本檔末「待與指導教授討論」#1 的 cell-level cluster bootstrap 方向 | 擬定 |
| S6 | 「持平」的定義 | **δ = 10%**：Tier 3 主表中，ANN 的 macro MAE ≤ 1.10 × `vt_ratio` 的 macro MAE 視為持平，內插、外插分別判定，並附報 P99RE。10% 約為 0.35／0.58 ps，與校準 cell 4→8 顆的收益 0.28／0.64 ps 同量級。 | 補充 REV §H-3 | **已鎖定（使用者 2026-12-17 確認；M2 尚無任何 test 結果）** |
| S7 | refit 的 epoch 數 | **維持與 M1 對齊**：每個 seed 以自己的驗證 VT 取 `best_epoch`（MLP）／`best_iteration`（LightGBM），再以 3 個 VT 從頭重訓，不改用各驗證 VT 的中位數（那會與 M1 逐 seed 做法不一致）。E2 兩個驗證 VT 的 3:2 權重由 S1 的等權表處理，不需重算 M1。 | 補充 REV §B-2 | **已鎖定（使用者 2026-12-17 確認）** |
| S8 | HPO 防洩漏 | 選參只用 E2 內層驗證；禁止跨外層折彙總選參；調參後相對預設的改善 < 2% 時沿用預設。**不得在 E1 預篩候選**：E1 的訓練與驗證含全部 4 個 VT，候選已間接看過 E2 留出 VT 的資料。流程見 S14。 | 補充 REV §D | 擬定 |
| S9 | 新增必跑對照（CPU、不需訓練） | (a) `k=1` 照抄 reference 表（Tier 2 下限，Tracker M1-06）。(b) 三個 oracle 比值上限（Tracker M1-07）：每組一個 `k`、每張表一個 `k`、每個格點序號一個 `k`。oracle 使用了 test 標籤，**只能當上限參考，不是方法**。結果決定 M2-REF 值不值得投入，並預先寫好「輸給 `vt_ratio`」時的結論。 | 補充 REV §B-3、§C-3 | 擬定 |
| S10 | ANN 的 E2 敘事 | 三問：零校準的代價（REF-T2 對 `vt_ratio` 差幾 ps）；同資訊下的增益（REF-T3 對 `vt_ratio`，唯一可宣稱勝過乘法之處）；尾端誤差（P99RE 為事先列出的次要指標）。 | 補充 REV §H-3 | 擬定 |
| S11 | MLP 輸出 | 每個含 test 的 MLP run 存 `test_pred.npz`（`rows`、`y_true`、`pred_ps`），讓 per-type 預測可串接後以 M1 相同的 scope 與 `micro_macro_metrics_v4` 重算，並可做 cell 層級配對 bootstrap。 | 已實作於 `src/plan_v4_train.py`（2026-12-17） | 已實作 |
| S12 | REF-T3 的定義 | **residual-on-`vt_ratio`**：以 4 顆校準 cell 算出 24 組 `k_vt`，基底預測為 `k_vt × delay_ref`，L1 MLP 學習殘差（或修正比值），讓全部 86 個 type 都用到同一批校準資訊。（L1 是 86 個獨立 type 模型，4 顆校準 cell 只覆蓋 4 個 type，若直接把校準 cell 當訓練資料，其餘約 82 個 type 實際上等同 Tier 2。）訓練與驗證須**排除 4 顆校準 cell 自己的列**。reference VT 自己的列 `k̂≡1`、殘差恆為 0，Stage 1（`{reference, 另一個 VT}`）只有 1 個 VT 帶有殘差資訊：輸入須加入連續特徵 `log k̂_vt`（由校準 cell 在該 VT 的資料算出，留出 VT 推論時也能算）。雙向配對 `(a→b)` 列為候選設計：Stage 1 有 2 個有向配對、列數不變，Stage 2 有 6 個配對、列數為 2 倍。「離散 `vt_ordinal` 容易學成階梯函數」是**推測**，未驗證。實作細節於程式設計時定案。 | 取代 Tracker 先前「L1 MLP + 校準 cell 資料」的籠統寫法 | 擬定（agy 與 Fable 審查提出） |
| S13 | REF-T2 是否執行 | 延後決定。**判準必須在看到 M1-07 之前寫成具體門檻**，不得事後看結果才決定（M1-07 用了 test 標籤）。例如算力或時程條件，或「oracle 上限相對 `vt_ratio` 的空間小於 X ps 則不跑」，X 與條件**由使用者定，尚未定**。若不跑，S5 的確認性比較收斂為 4 組。若要跑，設計候選為 paired-VT 訓練（任兩個不同訓練 VT 當 source→target，推論時固定 source=reference、target=留出 VT），與 M1-05 選項 (iii) 高度重疊，須一併決定。 | 補充 REV §B-3、§B-4 | **待使用者定判準** |
| S14 | HPO 流程 | **取代 REV §D-4 的 H1＋H2**：E2 內層直接搜 15–20 組固定候選，跑完 8 組內層切分（4 外層折 × 2 內層驗證 VT）× 8 代表 type ＝ 960–1,280 次單階段訓練（內層選參不需 refit）。每個外層折只用自己的 2 個內層驗證 VT 等權平均選最佳組，不經 E1 預篩。時間依 §D-4 實測（每次單階段訓練約 18–38 s）估 **5–13 hr**，比原 H1＋H2（704 次、3.5–7 hr）多約 1.5–6 hr；須待 S3 的 H0 試跑（含大 type）校正。 | 取代 REV §D-4 H1＋H2 | 擬定 |
| S15 | M1-05 Ridge+ 的定義 | 使用者 2026-12-17 決定**依 LIBMixer 的做法**（REV §B-4 選項 iii）。LIBMixer 論文文字（§3.2、§4.1.3、§4.2.1）：Ridge+ ＝ 在 Ridge 上加兩個修改 ——（1）log 正規化；（2）殘差連接：模型輸出只負責捕捉與 reference 的差異，最後把 reference 值加回去得到預測；論文消融顯示 Ridge+ 相對 Ridge 最多降低 MAPE 8.21%。**本專案的對應實作（解讀，待對照 PDF）**：目標 `r = signed_log(y) − signed_log(y_ref)`；特徵同 M1-02 的 `ridge_log_quad`，另加 `signed_log(y_ref)` 為輸入；預測 `ŷ = signed_log⁻¹(signed_log(y_ref) + r̂)`；`α` 用驗證 VT 選、再以 3 個 VT 重訓（S7，逐 seed）；scope 與 `vt_ratio` 相同（`primary` 163 cells × reference 有對應的列；另報 `matched_all`＝所有 cell 中 reference 有對應的列；**不寫 `all`**，E2_RVT 折有 1,372 列對應不到，與 Block 2 一致）。層級為 Tier 2（有 reference、零校準），與 LIBMixer 只用一個 foundry reference library 加目標 PVT 的設定相同。**我只讀了論文三節的文字抽取（雙欄排版亂序、沒看到公式）**：殘差是否在 log 域、特徵細節、是否多項式，以 PDF 原文為準，實作前須對照。reference VT 自己的列殘差恆為 0（同 S12 的陷阱），線性模型以它們當 `vt_ordinal` 的零點錨點。E1／E3 是否也跑 Ridge+：待定，建議先只做 E2（主軸）。 | 補充 REV §B-4；取代 Tracker M1-05 的待定狀態 | 方向已決定（使用者）；實作細節擬定。**實作狀態與紀錄（2026-12-19）**：程式已完成（`ridgeplus` 子命令、`--val-only`、`--open-test`）；驗證 VT 比較（S9）A／B／C 4 折等權 9.3911／9.8906／9.4008 ps（k=1 為 26.7258），A 與 C 差 0.0097 ps，B 4 折都較差。桌機 agent 於 2026-12-18 以 `--open-test` 跑出**變體 A** 的 test 結果（B、C 的 test 未開），HANDOFF 寫「使用者鎖定 A」；**使用者於 2026-12-19 確認變體 A 為其本人決定**（驗證 VT 比較先於開 test 的先後，僅有桌機 log 編號 S9→S10 與 HANDOFF 佐證，git 無法證明；論文如實註明）。主版本＝A，B、C 的 test 不再開；`ridge_plus_A/E2.jsonl` 的 `info.main_variant` 為 `C` 是程式預設的殘留，不代表實際變體（實際為 A）。論文須寫明：變體以 4 折合併的驗證 VT 比較選定，而這些驗證 VT 在其他折是 test VT。 |
| S16 | 最低訓練量（E2 refit） | 第二階段 refit 至少做 **500 次參數更新**：refit epoch 數＝max(`best_epoch`, ⌈500 ÷ 每個 epoch 的更新次數⌉)，每個 epoch 的更新次數＝⌈refit 列數 ÷ 1024⌉。對 E2 所有折、seed、type 一律套用；第一階段的早停與選點、M2-10 的候選與選參都不變；E1 沒有 refit，不適用。**動機**：小 type 每個 epoch 只有幾次更新，驗證 VT 離訓練範圍較遠時 `best_epoch` 可能只有 2–20，refit 因此訓練不足。M2-05 完整結果的 1,720 個 E2 模型中，有 319 個（19%）低於 500 次。**門檻依據（只用訓練與驗證欄位，未用 test 欄位）**：第一階段訓練 MAE 相對於同 type 練最久的 run，更新 30–100 次約 4.7 倍、100–200 次 1.8 倍、200–300 次 1.4 倍、300–500 次 1.1 倍，500 次以後約 1.0–1.2 倍，不再隨次數下降；取開始變平的位置。門檻 500 先由 2026-12-23 的部分結果（16／20 組）定出，完整結果仍支持同一數值。**報告**：原規則（S7）的結果留在主表；M2-10 選定最終設定後（四折都沿用 C0 時即為預設設定）再套用本規則，另列一行。變好或變差都報，500 不再更改。REF-T3 尚未執行，從一開始就採用。**揭露**：本規則是在看過 L1 MLP 的 E2 test 結果後才提出（提出時 16／20 組，定稿前已看過全部 20 組），論文須註明。**限制**：同一個 seed 的驗證曲線並不支持練更久（`best_epoch` 之後 150 個 epoch 沒有進步），依據是訓練誤差與不同 seed 的比較；不保證變好，外插折可能變差。 | 補充 S7，不取代 | **已鎖定（使用者 2026-12-25 確認；S16 尚無任何 test 結果）**。程式已實作，預設關閉 |

**S16 執行方式**（桌機；M2-10 完成後才跑）。已達 500 次的模型會從舊目錄複製，只重跑不足的；重下同一行即可續跑：

```powershell
$W = "F:\nldm-ann-work"
python scripts/plan_v4_m2_batch.py --exp E2 --min-refit-updates 500 --open-test `
  --reuse-from $W\runs\mlp_l1 --runs-root $W\runs\mlp_l1_min500 --cache-dir $W\data\cache\plan_v4
python scripts/plan_v4_m2.py aggregate --runs-root $W\runs\mlp_l1_min500 --method mlp_l1_min500 --exp E2 `
  --require-complete --cache-dir $W\data\cache\plan_v4 --out-root $W\m1
```

M2-10 有改設定的折要分開跑：加上 `--manifests <折>` 與選中的超參數，`--reuse-from` 改指 `$W\runs\mlp_l1_tuned`，其餘折用 `--manifests` 列出並沿用上面的指令。全部跑完再彙總一次。

**尚待決定（本修訂未代選）**：S13 的判準與門檻、Block 3–5 與 C2 在新範圍下的去留。S6、S7 已於 2026-12-17 鎖定；M1-05 Ridge+ 方向已決定為 LIBMixer 式（S15，實作細節待對照 PDF）；題目措辭使用者表示彈性高、不需保留「取代」二字，備用措辭之後再提。

---

## 現況稽核摘要（計畫啟動前必讀）

在開始任何 v4 訓練前，必須誠實盤點「目前已有什麼證據」與「哪些仍完全空白」：

- **已完成且可引用為動機／前處理證據**：
  1. Nangate45 Experiment A v2 負結果（per-table 64×64 MLP 在各 sparsity 均劣於 regular-grid bilinear LUT）。
  2. ASAP7 Plan v4 W1 資料查核（VERIFIED-DATA）：86 個 combinational function types（39 多 size、47 單 size）、`when`+`related_pin` 消除 95.46% 特徵衝突（5,707,315 → 0 rows）、7 項物理規則之 golden 遵守率與 slew 違反集中於 160→320 ps（59%）之分布。
  3. 舊版 42 維特徵 Global ANN vs Global Ridge 10-run 配對比較（`RESULTS_GLOBAL_ANN_RIDGE_COMPARISON.md`）：ANN 在 random-point / unseen-cell macro MAE 均顯著低於 raw-domain linear Ridge（13.06 vs 67.82 ps；22.33 vs 77.12 ps），但該批模型受 95.46% 特徵衝突汙染、混合 delay+transition、含 SEQ，且 ANN macro P99RE 仍達 103.28%–167.61%，**不可直接用來支撐 v4 的任何主線主張**。

### 1. 目前完全沒有實驗支撐的主張（Zero-Evidence Claims）

| 主張（來源） | 目前證據狀態 | 缺口說明 |
|---|---|---|
| **H1（合併不劣化 + 跨 VT/size 勝過縮放）**（PLAN v4 §3） | **無支撐** | 尚未訓練任何 v4 L0/L1 模型，也尚未執行 VT/drive-strength 比例縮放、Ridge-log、LightGBM 或 Ridge+。 |
| **H2（L2 精度損失集中於少數負遷移 types）**（PLAN v4 §3） | **無支撐** | 尚未訓練任何 L2（per-family）模型，無 per-type error 分解。 |
| **跨 VT（E2）與跨 size（E3）泛化能力**（PLAN v4 RQ2） | **無支撐** | 舊 40 runs 只有 `unseen_cell`（混雜 topology 與 size）與 `unseen_corner`，沒有 `leave-one-VT-out` 與 `leave-one-size-out`。 |
| **H3（亮點 A：硬約束使違反率降為 0 且 MAE 增幅 ≤ 5%）**（PLAN v4 §6） | **無支撐** | 僅有 W1 對 golden library 的統計，尚未實作 monotonic 架構／penalty，也不知無約束 ANN 的實際 violation rate。 |
| **H4（亮點 B：Conformal 達名目 coverage ±1% 且 OpenSTA 零漏報）**（PLAN v4 §7） | **無支撐** | 尚未實作 quantile heads、group-disjoint conformal，也無任何 `.lib` 寫回或 OpenSTA 執行紀錄。 |
| **「本模型已具備 sign-off 實用精度」**（隱含宣稱） | **無支撐（甚至已有反證警訊）** | 舊 Global ANN 的 macro P99RE 超過 100%，在補齊 v4 特徵並驗證新誤差前，不得宣稱高精度。 |

### 2. 尚未被排除的反向解釋（Unruled-Out Alternative Explanations）

1. **「ANN 勝過 Ridge 只是因為比較對象太弱（未做 log 轉換、未用 GBDT、未用工業界 reference scaling / Ridge+）」**（Anti-claim A1）
2. **「L1/L2 精度比舊 Global ANN 好，只是因為補上 `when`/`related_pin` 消除了 95.46% 衝突，而非階層式合併本身的效果」**（Anti-claim A2）
3. **「跨 VT 泛化其實暗中靠 target VT 的 pin capacitance 洩漏資訊」**（Anti-claim A3；舊 40 runs 未套用 reference pin cap 規則）
4. **「L2 輸給 L1 只是因為單一 family 模型參數量太小（under-parameterized），而非結構性負遷移」**（Anti-claim A4）
5. **「L2 的整體 micro 指標被佔 95.06% rows 的 AO/OA 掩蓋，小 family（INVBUF 0.73%、SIMPLE 4.21%）實際上崩壞」**（Anti-claim A5）
6. **「Conformal 在 held-out VT/size 分布偏移下違反 exchangeability 而失效，或為了達標導致區間過寬、OpenSTA 誤報率過高而無實用價值」**（Anti-claim A6）
7. **「無約束 ANN 本來就幾乎不違反 load/corner 約束，或 soft penalty 就夠了，不需要硬性 monotonic 架構」**（Anti-claim A7）
8. **「Table-level 誤差小不代表 STA path-level 正確；且 `.lib` 用 golden transition 掩蓋了 slew 傳播誤差」**（Anti-claim A8）

### 3. 現有計畫中建議刪減的實驗（Recommended Cuts from PLAN v4）

| 現有計畫項目 | 建議處置 | 刪減理由 |
|---|---|---|
| **E4（Leave-one-corner-out）全量（L1/L2 × 3 corners × 5 seeds）** | **Cut（移出主線；附錄最多留 1 組 L2 leave-TT-out）** | 3 corner 的 P/V/T 完全共線；leave-FF/SS-out 是兩點外插且不納入 gate，跑全量 L1/L2 耗時卻無法得出可辯護的 PVT 結論。 |
| **E1 holdout = 0.2** | **Cut（僅保留 holdout = 0.5）** | 7×7 table 僅 49 點，holdout 0.2（39 點訓練）過於寬鬆且與 0.5 重複；刪去可立即砍半 E1（含 L0）算力。 |
| **E3 中 22 個僅 2-size 的 types（44 個純外插 folds）** | **Cut（E3 聚焦於 ≥3 sizes 的 17 個 types）** | 僅 2 種 size 的 type 只能 1 點外推另 1 點，毫無統計與方法比較價值；聚焦 ≥3 sizes 可保留全部 ~42 個內插 folds 並節省 ~37% E3 算力。 |
| **L0 全量 2,000 tables × 5 seeds（10,000 個 MLP）** | **Trim 為分層抽樣 344 tables（86 types × 4，2026-12-05 鎖定）× 5 seeds**（2026-12-03 審查後由 3 seeds 改回 5） | L0 僅作 E1 random-point 基準，且已有 Nangate45 負結果。統計審查指出 3 seeds（df=2）的 t 臨界值 4.303 比 5 seeds 的 2.776 寬 1.55 倍，容易讓 L0→L1 gate 假 FAIL，且 L0/L1 seed 數不同無法完整配對，故 seeds 維持 5，只縮減 tables 數。 |
| **延伸 C（跨 VT few-shot）、L3 全量 5-seed、SEQ family、GF180 / IHP SG13G2** | **Cut（列為 Future Work）** | 超過碩士論文聚焦上限（`MAX_PRIMARY_CLAIMS = 2`），且在主線 W2–W8 尚未啟動前會嚴重分散精力。 |
| **舊 42 維特徵之補跑（unseen_corner / joint_unseen Ridge）** | **Cut** | 既有 10-run 結果已足作歷史動機；舊特徵含 95.46% 衝突，不值得再投入算力。 |
| **Target 變換 4 選 1 全量矩陣搜索** | **Trim 為 M0 Pilot（3–5 types）單次鎖定** | 僅在 sanity/pilot 階段比較 raw z-score / signed log / shifted log，選定 1 種即鎖定，不帶入全量實驗。 |

---

## Claim Map

> 依 `MAX_PRIMARY_CLAIMS = 2` 原則，將 PLAN v4 的 4 個 RQ 收斂為 **1 個核心主張（C1）+ 1 個支撐主張（C2）**，且 C2 嚴格以 C1 達標為前置 gate。

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|---|---|---|---|
| **C1（Primary）：階層式合併與跨條件泛化**<br>在消除 95.46% arc 特徵衝突後，將 delay model 從 L0（122,020 models）階層式合併至 L1（86 models）與 L2（4 models），能在 random-point 維持 non-inferior 精度，在 held-out VT 與 multi-size 內插展現跨條件泛化並優於無 reference 的最強簡單模型，且能明確定位負遷移來源。 | 解決 NLDM characterization 模型數爆炸與單表資料不足的雙重瓶頸，並回答 LIBMixer 未探討的合併粒度與無 reference 跨條件泛化問題。 | 1. E1（holdout 0.5）：L0→L1（及通過 gate 時之 L1→L2）macro MAE 比值之 paired 95% CI 上界 ≤ 1.10；同時揭示模型數／參數量 Pareto 取捨與負遷移 types。<br>2. E2（leave-one-VT-out）與 E3（≥3 sizes 內插）：無 reference ANN 穩定勝過 `Ridge-log`，並與 `LightGBM` 及有 reference 的 `Ratio Scaling` / `Ridge+` 誠實對照（標註資訊不對等）。 | Block 1, Block 2 |
| **C2（Supporting）：物理一致性與 Sign-off 安全邊界**<br>在合併模型上施加經 golden 驗證的硬性物理約束（load 單調、corner 排序）與 group-disjoint split conformal early/late 區間，可在 nominal MAE 增幅 ≤ 5% 下將硬約束違反率降至 0%，並在 OpenSTA path-level 驗證中提供可量化悲觀代價的模型誤差安全邊界。 | 彌補純 ML 點預測無法直接用於 STA sign-off 的實務缺口（物理違反會導致 STA 行為異常，點誤差會造成 setup/hold 漏報）。 | 1. 硬約束版本之 load 單調與 corner 排序 violation rate 均為 0%，且 nominal MAE 較無約束版本增加 ≤ 5%。<br>2. E1 conformal 區間在 test 上達名目 coverage（setup 99% / hold 99.9%，誤差 ±1%），並誠實揭露 E2 分布偏移下的 coverage 變化與區間寬度。<br>3. OpenSTA（`ibex` 或 `aes`，啟用 CRPR）讀入無錯誤，報告漏報違例數（目標 0）與誤報悲觀代價。 | Block 3, Block 4, Block 5 |

---

## Anti-claims and how each is ruled out

| Anti-claim | Ruled out by | Block |
|---|---|---|
| **A1**：ANN 的優勢只來自比較對象太弱（未用 log-domain 線性模型、GBDT，或工業界 reference scaling / Ridge+）。 | 與無 reference 最強簡單基準（`Ridge-log`、`LightGBM`）在同資訊下對決，並與有 reference 實務基準（`Ratio Scaling`、`Ridge+`）分組比較且明示資訊不對等；若 ANN 未勝出則收窄主張。 | Block 1, Block 2 |
| **A2**：合併模型的精度提升其實來自補齊 `when`/`related_pin` 消除 95.46% 衝突，而非合併（資料共享）本身。 | L0、L1、L2 全部使用**同一套 v4 無衝突特徵**，於相同 E1 manifest 比較，將特徵修復效應與合併粒度效應完全分離。 | Block 1 |
| **A3**：跨 VT 泛化暗中靠 held-out VT 的 pin capacitance 洩漏資訊。 | E2 主線強制使用 reference VT（RVT；held-out 為 RVT 時用 LVT）之 pin cap，並做「完全不含 pin cap」消融與「VT one-hot 負對照」。 | Block 2 |
| **A4**：L2 劣於 L1 只是因為單一 family 模型容量不足（under-parameterized），而非負遷移。 | 在 Block 1 加入 capacity-matched L2 消融（加大 L2 hidden size 使容量顯著提升），檢查失敗 types 是否仍集中於相同 topology/arc 族群。 | Block 1 |
| **A5**：L2 的表現被佔 95.06% rows 的 AO/OA 掩蓋，小 family（INVBUF、SIMPLE）表現崩壞。 | 強制執行「無加權 vs type 等權重抽樣」消融，並分 family 報告 macro MAE 與 P99RE。 | Block 1 |
| **A6**：Conformal 在 held-out 分布偏移下失效，或為了達標導致區間過寬、OpenSTA 誤報率過高而無實用價值。 | 分開評估 E1（table-disjoint）與 E2（VT-disjoint）之 empirical coverage 與區間寬度，對照固定 margin 基準，並在 OpenSTA 量化漏報數 vs 誤報數（悲觀代價）。 | Block 4, Block 5 |
| **A7**：無約束 ANN 本來就幾乎不違反物理約束，或 soft penalty 就足夠，不需要硬性 monotonic 架構。 | 進行三方消融：Unconstrained vs Soft-Penalty-Only vs Hard-Monotonic + Soft-Penalty，直接比較 violation rate 與 nominal MAE 代價。 | Block 3 |
| **A8**：Table-level 精度不代表 STA path-level 結果；且 `.lib` 使用 golden transition 掩蓋 slew 傳播誤差。 | 以真實 OpenROAD ASAP7 電路跑 OpenSTA（啟用 CRPR），呈現 path slack / WNS / TNS 與違例端點一致性；並在論文明確揭露 golden transition 假設為誤差下界限制。 | Block 5 |

---

## Storyline

- **Main text must prove（5 個 Core Blocks，全為 MUST-RUN）**：
  1. **Block 1（Main anchor + Granularity isolation）**：在 v4 無衝突特徵下，L0 → L1 → L2 的 E1（holdout 0.5）精度、模型數／參數量取捨、L2 權重與容量消融，以及負遷移分解。
  2. **Block 2（Strongest simple model + Generalization boundary）**：E2（leave-one-VT-out，標註內插 vs 外插）與 E3（≥3 sizes 內插／外插分開報告）上，L1/L2 與 `Ridge-log`、`LightGBM`、`Ratio Scaling`、`Ridge+` 的對決，加上 pin cap 與 VT 編碼消融。
  3. **Block 3（Novelty isolation — Highlight A）**：物理一致性三方消融（無約束 vs soft penalty vs hard monotonic），驗證 load/corner 0% 違反率與 ≤ 5% MAE 代價，及 slew 大值區與有效操作區分層表現。
  4. **Block 4（Novelty isolation — Highlight B）**：Quantile + group-disjoint conformal 區間在 E1 與 E2 的 coverage、區間寬度、方向性尾端誤差與硬約束保留率。
  5. **Block 5（Downstream STA & Failure analysis）**：寫回 `.lib` 並於 OpenSTA（`ibex` 或 `aes`，CRPR 開啟）驗證 setup/hold slack、漏報 vs 誤報代價，並剖析最差 cell families 與失敗模式。

- **Appendix can support（NICE-TO-HAVE / 背景佐證）**：
  - 歷史動機證據：Nangate45 per-table 負結果摘要、W1 95.46% 衝突與 6.1 golden 約束審計表、舊 42 維特徵 Global ANN vs Ridge 10-run 配對結果（含 seed 23 分析）。
  - 選做診斷（僅在 M4 完成後有餘裕時補跑）：L2 單一 `leave-TT-out` 內插（1 corner fold）、E5 Pareto 圖上的 L3 單 seed 參考點。
  - 完整 per-type error 明細表與逐 seed 95% CI 附表。

- **Intentionally cut（明確刪減，不進入實驗排程）**：
  - E4 `leave-FF-out` / `leave-SS-out` 與所有 L1 E4 runs（P/V/T 共線、兩點外插）。
  - E1 holdout = 0.2（與 0.5 重複）。
  - E3 僅 2 種 size 的 22 個 types（純 1-to-1 外插）。
  - L0 2,000 tables × 5 seeds 全量（縮減為 344 tables × 5 seeds）。
  - 延伸 C（few-shot VT 校準）、SEQ family、GF180 / IHP SG13G2 外部驗證、舊 42 維特徵補跑。

---

## Experiment Blocks

> **共用規範（所有 Blocks 適用）**：
> - **資料集**：ASAP7 combinational 4 families（SIMPLE、AO、OA、INVBUF；167 `cell_base`、86 function types、122,020 delay tables、5,978,980 rows），目標為 delay（`cell_rise`、`cell_fall`）。
> - **共用特徵（v4 無衝突特徵）**：`log_slew`、`log_load`、corner ordinal（FF=0/TT=1/SS=2；**不另外輸入 V、T**：3 個 corner 的 P/V/T 完全共線，V、T 不提供額外資訊，且會讓 corner 單調約束被繞過，見 Block 3）、drive strength、pin cap（依 Block 規則）、VT ordinal（SLVT=0 < LVT=1 < RVT=2 < SRAM=3）、rise/fall、`timing_sense` one-hot、`when` 固定長度 side-input 狀態、`related_pin` canonical role；L2 另加 Boolean 結構與 function type 描述子。禁止 cell/type ID embedding。
> - **近零 delay 規則（2026-12-03 鎖定）**：既有 `metrics.py` 只排除 |y| ≤ 機器 epsilon，**沒有**物理底線。v4 規定：relative error（含 P90/P99RE）只在 **|y_true| ≥ 1 ps** 的點上計算；|y_true| < 1 ps 的點（含負 delay）改報 MAE 與 max absolute error，並報告其佔比。M0-01 完成後先統計 < 1 ps 的列數，若超過 1% 再重新檢討門檻；門檻一經鎖定不得依結果調整。負 delay（4,280 rows）的 target 變換規則於 M0-03 鎖定。
> - **Target 變換已鎖定為 `zscore`（M0-03r，2026-12-05；第一次 M0-03 未收斂已作廢）**：15/15 runs 收斂（`epochs_run` 317–2019 < 3000），5-type validation macro MAE 均值 **`zscore` 1.4389 ps** 勝過 `shifted_log`（1.5942 ps）與 `signed_log`（1.6456 ps），與次佳差距 10.79% ≥ 2% 未觸發平手，合併負 delay MAE 1.7929 ps（n=14）通過檢查；詳見 `experiments/plan_v4/m0/M0-03r/summary.md`。
> - **防洩漏**：所有 split 在 group/table 層完成後才展開；normalization、超參數、early stopping、conformal calibration 皆禁止觸及 test labels。
> - **Seeds**：所有模型（含 L0）一律 5 seeds（`11, 23, 37, 53, 71`）。
> - **Validation（2026-12-03 實作於 `src/plan_v4_splits.py::resolve_split`）**：validation 一律從 train partition 以 group 為單位切出，test partition 不變。E1、E3、E4：以 seed 決定的約 10% **整張 table** 為 validation（E1 中這些 table 的 train 點成為 validation，test 點仍為 test；L0 除外，見 Block 1「L0 訓練協議」）。E2：從 held-out 與 reference 以外的 2 個訓練 VT 中依 seed 輪替留出 1 個 VT（2026-12-04 修正；評 test 前須 refit，見下一條）。E3 不採 leave-one-size-out validation，因為 3-size types 再扣掉 1 個 size 後只剩 1 個訓練 size；因此 E3 的 early stopping 反映的是 table 層級而非跨 size 的誤差，列為限制。
> - **E2 refit（2026-12-05 鎖定）**：E2 的 validation VT 只能從「held-out 與 reference 以外」的 2 個 VT 輪替，內插 fold 會有部分 seed 把端點 VT 拿去當 validation（`E2_LVT` 的 seeds 11/37/71 留出 SLVT；`E2_RVT` 的 seeds 23/53 留出 SRAM），使訓練集只剩同一側 2 個 VT，held-out VT 的預測從內插變成外插。因此所有 E2 模型一律兩段式：先用 validation VT 選定訓練長度與超參數（MLP 為 `best_epoch`；LightGBM 為 `best_iteration`；Ridge-log / Ridge+ 為 `alpha`），再以全部 3 個訓練 VT（train + validation）從頭重訓到該設定後才評 test。manifests 不變。
> - **小 type 的 validation 保底（2026-12-05 鎖定）**：E1/E3/E4 的 validation 以全域約 10% 整張 table 抽取，只有 24 張 table 的 8 個 types（`BUFx4f/6f/12f/16f`、`HB1–4`）在部分 seed 可能抽不到任何 validation table。per-type 或 per-family 訓練時，若某 type 在該 seed 沒有 validation table，就在該 type 的訓練 tables 中取 `mix64(hash(TABLE_KEY) ^ seed ^ salt)` 最小的 1 張改為 validation（salt 與 `validation_table_mask` 的 "VALIDATE" 相同）。manifests 不變，保底規則由訓練器實作並記錄於輸出。
> - **基準方法的 log 與負 delay（2026-12-05 鎖定）**：`Ridge-log`（M1-02）與 `Ridge+`（M1-05）的 log 一律用 `signed_log(y) = sign(y)·log1p(|y|)`（reference delay 同樣處理），不依賴訓練集最小值，也不截斷；標準化時跳過訓練集中變異為 0 的欄位。ANN 的 target 變換仍為 M0-03r 鎖定的 `zscore`。

### Block 1: 階層式合併粒度、負遷移與 L2 平衡消融（E1 Random-Point）
- **Claim tested**：C1（RQ1、H1 前半、H2）；排除 A1（E1 部分）、A2、A4、A5。
- **Why this block exists**：建立 v4 無衝突特徵下的主錨點（main anchor），檢驗從 L0 → L1 → L2 合併是否維持 non-inferior 精度，並量化模型數／參數量取捨與負遷移來源。
- **Data / split**：E1 random-point（**僅 holdout = 0.5**），每張 7×7 table 內以固定 seed 切分 train/test，validation 依共用規範以整張 table 切出（L0 除外，見下方「L0 訓練協議」；所有方法共用完全相同的 test 點）。L0 在分層抽樣之 344 張 tables 上評估；L1/L2 報告全量 122,020 tables 及 L0 抽樣交集兩組結果。
- **L0 子集（2026-12-05 鎖定，取代 W2 的 2,000 張清單）**：原 2,000 張清單沒有按 VT 分層，AO32 缺 LVT、AOI32 缺 SRAM。改由 `src/plan_v4_splits.py::l0_table_sample`（seed 20261205）從全量 122,020 張 delay tables 重抽 **344 張 = 86 types × 4 張**：每個 type 的 4 張 SLVT/LVT/RVT/SRAM 各 1 張、FF/TT/SS 各至少 1 張、`cell_rise`/`cell_fall` 各 2 張；重複的第 4 個 corner 依打亂後的 type 順序輪替 FF/TT/SS（各約 29/29/28），每個 type 內 VT 與 (corner, rise/fall) 的配對隨機排列。缺少任何 (VT, corner, rise/fall) 組合的 type 直接報錯。清單由桌機以 `scripts/plan_v4_w2.py --only-l0` 產生並更新 `manifest_index.json`，在任何 L0 訓練前 commit。
- **L0 訓練協議（2026-12-05 鎖定）**：L0 不套用 E1 的整張 table validation（否則約 10% 的 L0 表沒有訓練點）。每張表的 test 點與 L1/L2 完全相同（`random_point_test_mask`，24 點）；其餘 25 點以 `mix64(hash(TABLE_KEY + slew + load) ^ seed ^ salt)`（salt 為 ASCII "L0VALID"，與 test 遮罩的 hash 區隔）取最小的 5 點為 validation、20 點為 train。輸入只用 `log_slew`、`log_load`（表內其他特徵皆為常數），target 為 `zscore`。架構與正則化在 M2-01 前以少量 L0 表的 validation 結果鎖定一次，避免 L0 成為刻意削弱的對手。
- **Compared systems（3 Baseline Families）**：
  - 無 reference：`L1 MLP`（86 models）、`L2 MLP`（4 models，比較「無加權」vs「type 等權重」及「capacity-matched 加大版」）、`Ridge-log`、`LightGBM`。
  - 單表／插值基準：`L0 per-table MLP`（抽樣 tables）、`bilinear LUT`（同表訓練點插值，標註僅適用於 E1）。
  - 有 reference：`Ridge+`（以同表訓練點 bilinear 結果為 reference，標註資訊量）。
- **Metrics**：
  - 決定性指標：per-cell macro MAE、micro MAE、RMSE、P50/P90/P99 relative error、R²（全體與分 family：SIMPLE/AO/OA/INVBUF）。
  - 成本指標：模型數、總參數量、單次推論延遲（ms / 10k points）、訓練時間。
  - 診斷指標：L1 vs L2 per-type MAE ratio 分布（列出最差 10 個負遷移 types）。
- **Setup**：L0/L1/L2 均採小型 MLP（2–3 層 × 32–128），L2 capacity-matched 消融測試 3–4 層 × 256；超參數僅由 validation loss 挑選；5 seeds。
- **Statistics**：Mean ± SD、paired seed difference 與 95% t-CI；明註 5 seeds 共享相同底層 library，CI 屬描述性區間。L0→L1 gate 的主判定改用 86-type paired bootstrap（見 Success criterion），5-seed t-CI 只附報。
- **Success criterion**：
  - **L0 → L1 Gate（2026-12-05 鎖定口徑；單尾部分暫定，待指導教授確認）**：唯一主判定是在 344 張表上，以 type 分組（86 組）的 macro MAE 比值 R = MacroMAE(L1) / MacroMAE(L0)（先算兩者各自的 86-type 平均，再相除；不是各 type 比值的平均），每個 type 的 MAE 先取 5 seeds 平均，再對 86 個 types 做 paired bootstrap（10,000 次、numpy `default_rng(20261205)`）；**R 的單尾 95% 上界 ≤ 1.10 為 PASS**。5-seed paired t-CI、有覆蓋到的 cell_base macro MAE（明註 cell 數 < 167）與 micro MAE 只附報，不得取代或推翻主判定。
  - **L1 → L2 Gate**：全量上 L2/L1 macro MAE 比值之 paired 95% CI 上界 ≤ 1.10（PASS）；若 FAIL 則停在 L1 並將負遷移分解作為 RQ1 核心發現。
  - 無 reference L1/L2 顯著優於 `Ridge-log`，且對 `LightGBM` 展現可比或更佳之精度／部署成本比。
- **Failure interpretation**：若 L0→L1 gate 失敗，檢查 `when`/`related_pin` 編碼或 target 縮放是否仍有殘餘衝突；若 L1→L2 失敗但 L0→L1 成功，此非研究失敗，直接以 L1 為主要合併層級，將「哪些 family/types 不宜跨 topology 合併」作為重要貢獻報告。
- **Table / figure target**：第 4 章 Table 1（E1 精度與 baseline 總表）、Fig. 1（E5 合併粒度 Pareto 圖：模型數／參數量 vs macro MAE）、Fig. 2（L1→L2 per-type 負遷移長條圖）。
- **Priority**：**MUST-RUN**

### Block 2: 跨 VT 與跨 Size 泛化邊界與最強簡單基準對決（E2 & E3）
- **Claim tested**：C1（RQ2、H1 後半）；排除 A1、A3。
- **Why this block exists**：驗證合併模型在**完全沒有 target table**（因此不存在 LUT）的跨條件場景中是否真正泛化，並與工業界最直接的替代方案（`Ratio Scaling`、`Ridge+`）及最強無 reference tabular 模型（`Ridge-log`、`LightGBM`）正面交鋒。
- **Data / split**：
  - **E2（Leave-one-VT-out）**：4 folds 輪替（SLVT、LVT、RVT、SRAM），group-disjoint by VT。**明確標註內插 vs 外插**：held-out LVT / RVT 為 **VT 軸內插（interpolation）**；held-out SLVT / SRAM 為 **VT 軸外插（extrapolation）**，分開彙整。Pin cap 強制用 reference VT（RVT；held-out 為 RVT 時用 LVT）。
  - **E3（Leave-one-size-out）**：聚焦於 **≥ 3 sizes 的 17 個 function types**（涵蓋全部 ~42 個**內插 folds**，外加端點**外插 folds**，兩者嚴格分開報告）。Pin cap 使用該 cell 本身值（明文揭露來自 characterization）。
- **Compared systems**：
  - 無 reference（資訊對等）：`L1 MLP`、`L2 MLP`（視 Block 1 gate）、`Ridge-log`、`LightGBM`。
  - 有 reference（**明示資訊不對等**：額外取得同 cell 的 reference table）：`Ridge+`（log-domain reference residual，零樣本）；`VT/Size Ratio Scaling`（`k × delay_ref`；E2 另使用校準 cell 的 held-out VT 資料）。E2 的三層分級見下方「E2 資訊分級」。
  - **縮放係數來源（2026-12-03 鎖定；禁止使用被評分的 held-out test 資料估計，E2 校準 cell 的資料不列入評分）**：
    - `k_vt`（E2，2026-12-05 修訂並鎖定於 `experiments/plan_v4/E2_calibration_cells.json`）：held-out VT 在訓練資料中完全不存在，無法從訓練集估計。改採業界實務：假設新 VT 只特性化一小組**校準 cell**。
      - **主規格（唯一，不得事後替換）**：每個 family 取最基本的閘的最小 size：`INVxp33`（INVBUF）、`NAND2xp33`（SIMPLE）、`AOI21xp33`（AO）、`OAI21xp33`（OA）。原規則「每個 family 取 drive 最小的 cell」會選到 `A2O1A1O1Ixp25`、`NAND5xp2` 等罕見的多輸入堆疊閘，OA 有 13 顆 0.33 並列而規則未定義；罕見 cell 不能代表整個 family 的 VT 縮放，會讓這個基準變弱。此修訂於任何 M1/M2 結果產生前完成。
      - **計算**：以完整格點鍵（`cell_base`、`corner`、`output_pin`、`related_pin`、`timing_sense`、`timing_type`、`when`、`table_type`、`slew`、`load`，浮點取 9 位小數）把校準 cell 在 held-out VT 與該 fold `reference_vt` 的格點一一對應；依 family × rise/fall × corner 分 24 組，只用 `delay_ref ≥ 1 ps` 的格點（不對 `delay_heldout` 篩選），取 `delay_heldout / delay_ref` 的中位數為 `k_vt`，預測為 `k_vt × delay_ref`。對應率要在程式中斷言。
      - **評分排除**：這 4 顆只在 E2 的跨方法 test 評分中排除（所有方法一致，163 cells）；訓練與 validation partition 不變；E1、E3 與 Blocks 3–5 一律使用全部 167 cells。不使用校準資料的方法另報 167 cells 的結果。
      - **敏感度分析（只附報，不得取代主結果）**：(1) 每個 family 2 顆（加入 `BUFx2`、`NOR2xp33`、`AO21x1`、`OA21x2`）；(2) x1 drive 4 顆（`INVx1`、`NAND2x1`、`AOI21x1`、`OAI21x1`）；(3) 只用 `INVxp33` 套用到所有 family。比較不同校準組時，評分範圍取「排除所有候選校準 cell 後」的共同 cells。另附 24 組 `k_vt` 數值表。
    - `k_size`（E3）：只用同 type 的**訓練 sizes**，對每個格點位置（slew 第 i 格、load 第 j 格，arc／VT／corner 相同）擬合 delay ≈ a + b / size，再內插／外推到 held-out size；不使用 held-out size 的任何值。（2026-12-05 修訂：ASAP7 的 load 軸隨 drive 等比例放大，各 size 的數值 load 不同，原文「同一 (slew, load) 格點」無法對應；同一格位置代表相同的相對負載 load/drive。）
  - **E2 資訊分級（2026-12-05 鎖定，Table 2 分欄呈現）**：(1) 無 reference：`L1/L2 MLP`、`Ridge-log`、`LightGBM`，沒有任何 held-out VT 資料，只用 reference VT 的 pin cap；(2) 有 reference、零樣本：`Ridge+`，使用目標 cell 在 reference VT 的 delay 表，不使用校準 cell 的 held-out 資料；(3) 有 reference 加校準：`VT Ratio Scaling`，額外使用 4 顆校準 cell 的 held-out VT 資料。表中須註明：在 SLVT/SRAM fold，(1)(2) 是 VT 軸外插，(3) 因已看過該 VT 的校準 cell，實際上是同 VT 內跨 cell 遷移。
  - **reference 對應不到的列（2026-12-05 鎖定）**：`E2_RVT` 的 test 比其他 fold 多 1,372 列（28 張表：`HAxp5`、`XOR2`、`XNOR2` 在 RVT 有、在 reference VT = LVT 沒有的 arc）。不補值。「有完整對應」沿用上方 `k_vt` 的 10 欄格點鍵（浮點 9 位小數）。E2 主表一律為「163 cells（排除校準 cell）× reference 有對應的列」，所有方法相同；附報：無 reference 的方法另報「167 cells × 全部列」，`Ridge+` 另報「167 cells × reference 有對應的列」。每個 fold 的對應率寫入輸出。
  - 內部消融（E2）：`VT ordinal` vs `VT one-hot`（負對照）；`reference pin cap` vs `no pin cap`。
- **Metrics**：Per-cell macro MAE、micro MAE、P90/P99RE、R²，分別按「內插 vs 外插」與「per-family」報告；E3 另報告 per-type 分布。
- **Setup**：沿用 Block 1 鎖定之架構與 target 變換；validation 依共用規範（E2 從非 reference 的 2 個訓練 VT 依 seed 輪替留出 1 個，選定訓練長度與超參數（MLP 為 `best_epoch`，其他方法見共用規範「E2 refit」）後以 3 個訓練 VT 全部重訓（refit）再評 test；E3 為整張 table）；5 seeds。
- **Statistics**：（**擬由本檔開頭 S5 取代**：E2 只逐折描述，區間改用 cell 層級配對 bootstrap；審閱確認前以下舊寫法僅供參考。）E2 以（seed × held-out VT fold）為配對單位，分別對內插（2 folds × 5 seeds）與外插（2 folds × 5 seeds）報告 paired difference 與 95% CI（明註 fold 間共享 cells，非完全獨立）。
- **Success criterion**：
  - 無 reference ANN 在 E2 內插與 E3 內插均顯著優於 `Ridge-log`，且與 `LightGBM` 具競爭力；VT ordinal 顯著優於 VT one-hot；移除 pin cap 後不致完全崩壞（證明非純洩漏）。
  - 與有 reference 的 `Ratio Scaling` / `Ridge+` 比較時，無論勝負皆如實呈現；若無 reference ANN 輸給有 reference scaling，則明確界定貢獻為「零 reference table 下的泛化能力」。
- **Failure interpretation**：若無 reference ANN 在 E2 外插（SLVT/SRAM）或 E3 端點外插表現明顯惡化，誠實界定方法適用邊界為「內插區間」；若在 E2 內插也輸給 `Ridge-log` 或 `LightGBM`，則必須在進入 Block 3–5 前重新檢視特徵或收窄「深度學習優勢」主張。
- **Table / figure target**：第 4 章 Table 2（E2 跨 VT 內插／外插，依三層資訊分級分欄）、Table 3（E3 跨 size 內插／外插結果）、Fig. 3（pin cap 與 VT 編碼消融圖）。
- **Priority**：**MUST-RUN**

### Block 3: 物理一致性約束隔離消融（亮點 A）
- **Claim tested**：C2（RQ3、H3）；排除 A7。
- **Why this block exists**：證明硬性物理約束結構（針對 golden 遵守率 ≥ 99.9% 的 load 單調與 corner 排序）確有必要且代價可控，同時妥善處理 slew 單調的 1.64% golden 例外（特別是 160→320 ps 佔 59% 的特性）。
- **Data / split**：採用通過 Block 1 gate 之主模型層級（L1 及／或 L2），於 E1（holdout 0.5）與 E2（leave-one-VT-out）評估；5 seeds。
- **Compared systems（3-way ablation）**：
  1. `Unconstrained MLP`（無約束基準）
  2. `Soft-Penalty-Only MLP`（load、corner、VT、slew 皆用懲罰項）
  3. `Hard-Monotonic + Soft-Penalty MLP`（主方法：對 `log_load` 與 `corner_ordinal` 採非負權重／monotonic 結構；**模型不輸入 V、T**，因此 corner 單調無法經由無約束的 V/T 分支被抵銷（2026-12-03 審查修正），對 VT 採 pairwise ranking penalty，對 slew 採分區 soft penalty，避免強壓 160→320 ps 之真實非單調區）。
- **Metrics**：
  - 約束指標：load 單調 violation rate（目標 0%）、corner 排序 FF≤TT≤SS violation rate（目標 0%）、VT 排序 violation rate、slew 單調 violation rate（分層報告 slew ≤ 160 ps vs 160→320 ps，對照 golden 基準）、rise/fall 方向保留率。
  - 精度代價：nominal macro/micro MAE、P99RE 相對 Unconstrained MLP 的變化率（%）。
  - 操作區分層：有效操作區內（slew ≤ 320 ps、load ≤ max_capacitance）vs 區外誤差。
- **Setup**：與 Block 1/2 相同訓練預算與 5 seeds；penalty 權重僅在 validation 上調整（同時看 val MAE 與 val violation rate）。
- **Statistics**：5 seeds paired difference 與 95% CI（Hard-Monotonic vs Unconstrained）。
- **Success criterion**：Hard-Monotonic 版本之 load 單調與 corner 排序 violation rate 均為 **0.0%**，VT violation rate 顯著低於無約束版本，且 nominal macro MAE 增幅 **≤ 5%**（H3）。
- **Failure interpretation**：若 Unconstrained MLP 本身 violation rate 已近 0%，改強調「硬約束提供架構層級保證（worst-case = 0）而非經驗性低違反率」；若 Hard-Monotonic 使 MAE 增幅 > 5%，則改用 Soft-Penalty 版本作主推並誠實報告架構限制。
- **Table / figure target**：第 5 章 Table 4（物理約束三方消融與 golden 對照表）、Fig. 4（MAE 代價 vs Violation Rate 曲線與大 slew 區分層圖）。
- **Priority**：**MUST-RUN**

### Block 4: Sign-off 安全區間校準與分布偏移壓力測試（亮點 B）
- **Claim tested**：C2（RQ4、H4）；排除 A6（table-level 部分）。
- **Why this block exists**：驗證 quantile heads 結合 group-disjoint split conformal calibration 能否輸出物理合法（同樣滿足 load 單調、corner 排序、q_low 下限）且達標的 early/late 區間，並誠實檢驗跨 VT 分布偏移下 conformal 的極限。
- **Data / split**：
  - **E1（table-disjoint calibration）**：從 training partition 以 **table 為單位**切出 calibration tables（不可逐點切分），評估於 E1 test。
  - **E2（VT-disjoint calibration）**：於訓練用 3 個 VT 中採 nested leave-one-VT-out 估計 calibration score，評估於 held-out VT。
  - **目標 coverage（訓練前鎖定）**：setup 側（late / 上界）**99.0%**；hold 側（early / 下界）**99.9%**（因 hold 違例無法靠降頻修復）。
- **Compared systems**：
  1. `Fixed-Margin Heuristic`（於 nominal 預測上直接加減固定百分比或固定驗證集倍數 $\pm k\sigma$，工業界簡易保守邊界基準）。
  2. `Uncalibrated Quantile MLP`（pinball loss 輸出 q_low / median / q_high，未經 conformal 校準）。
  3. `Conformal Quantile MLP`（主方法：monotonic-constrained quantile heads + group-disjoint split conformal）。
- **Metrics**：
  - Empirical coverage（整體、per-family、以及 hold 高風險區：FF corner × 小 load）。
  - 區間寬度（絕對 ps 與相對 %，以中位數與 P90 報告）。
  - 分方向低估／高估比例、P99/max 漏報誤差。
  - `q_low` 與 `q_high` 本身的 load/corner 硬約束 violation rate（必須維持 0%）。
- **Setup**：沿用 Block 3 之 Hard-Monotonic 骨幹，改為 3-head（q_low, median, q_high）pinball loss；5 seeds。
- **Statistics**：5 seeds 之 coverage mean ± SD / 95% CI 與寬度配對比較。
- **Success criterion**：
  - E1 test 上 empirical coverage 落在名目目標 **±1%** 內（setup 98–100%，hold ≥ 98.9%），且區間寬度顯著窄於達同等 coverage 的 Fixed-Margin Heuristic。
  - `q_low` / `q_high` 硬約束 violation rate = 0%。
  - E2 上如實報告 coverage 偏移程度（不強求必達標，但須量化失效幅度）。
- **Failure interpretation**：若 E2 出現顯著 under-coverage，明確將 conformal 保證界定於「同分布／table-disjoint（E1）」情境，並分析 group-conditional calibration 作為改進或限制說明；若區間寬度過大（如 > 50% nominal delay），代表底層模型殘差仍大，需誠實報告悲觀代價。
- **Table / figure target**：第 5 章 Table 5（E1/E2 Coverage、區間寬度與基準比較表）、Fig. 5（FF × 小 load 區間覆蓋與寬度散佈圖）。
- **Priority**：**MUST-RUN**

### Block 5: 下游 OpenSTA Path-Level 驗證與失敗模式分析
- **Claim tested**：C2（RQ3、RQ4）；排除 A6（path-level 部分）、A8。
- **Why this block exists**：回答 EDA 審稿人最核心的質疑——table-level 誤差與 per-arc conformal 區間，放進真實電路跑 STA 時到底能不能用？會不會漏報違例？悲觀誤報代價多高？
- **Data / split**：挑選至少 1 個 OpenROAD ASAP7 標準電路（優先 `ibex`，若時間允許加 `aes`），使用 Block 3/4 產出之預測 delay 寫回 `.lib`（**transition 使用 golden 並於正文顯著揭露**），於 OpenSTA 針對 SS（setup）與 FF（hold）corner 執行 STA，**強制啟用 CRPR**，依 PLAN v4 §7.1 方向性套用 early/late（Setup：launch late + data late + capture early；Hold：launch early + data early + capture late）。
- **Compared systems**：
  1. `Golden .lib`（標準答案）
  2. `Unconstrained ANN .lib`（無物理約束點預測）
  3. `Constrained Nominal ANN .lib`（亮點 A 點預測）
  4. `Constrained Early/Late Conformal .lib`（亮點 A + B 區間預測）
- **Metrics**：
  - 工具相容性：OpenSTA 讀取錯誤數（目標 0）、max_transition 違例核對。
  - Path-level 精度（Nominal vs Golden）：top-K critical paths slack MAE/RMSE/max error、WNS 誤差、TNS 誤差、critical path 排序一致性（Spearman / top-K overlap）。
  - Sign-off 安全與代價（Early/Late vs Golden）：setup 與 hold 的**漏報違例端點數（False Negatives，目標 0）**與**誤報違例端點數（False Positives，悲觀代價）**、WNS 額外悲觀量（ps）。
  - 失敗模式分析：列出 worst-5 cell families / arcs，剖析誤差來自哪些結構特徵（如多輸入 AO/OA `when` 狀態或負值／大 slew 區）。
- **Setup**：使用 Block 3/4 表現最具代表性之 seed（並於 3 個 seeds 檢查 WNS/FN/FP 穩定性），固定 OpenSTA 版本與 SDC 約束。
- **Statistics**：報告 3 seeds 下 WNS/TNS/FN/FP 的範圍（min–max）與中位數。
- **Success criterion**：OpenSTA 讀入 0 錯誤；Constrained Nominal 較 Unconstrained 減少異常路徑行為；Constrained Early/Late 相較 Nominal 顯著降低 setup/hold 漏報數（理想為 0），且誤報代價在可解釋範圍內。
- **Failure interpretation**：若 Early/Late 仍出現漏報，追蹤漏報路徑是否經過 E2 外插 cell 或受 golden transition 假設以外的 arc 累積誤差影響；若誤報過多，以 tradeoff 曲線（調整 target coverage 如 95%/99%）呈現安全與悲觀的取捨。
- **Table / figure target**：第 6 章 Table 6（OpenSTA `ibex` setup/hold path slack、WNS/TNS、FN/FP 總表，格式參考 LIBMixer Table 7）、Fig. 6（Predicted vs Golden path slack 散佈圖與 worst-case cell family 剖析圖）。
- **Priority**：**MUST-RUN**

---

## Run Order and Milestones

> 原則：先驗證資料與防洩漏，再跑最強簡單基準，才投入大量 GPU 訓 ANN；每個 Milestone 皆設明確 **Stop / Go Gate**。

| Milestone | Goal | Runs（對應 Tracker） | Decision Gate（Stop / Go） | Est. Cost | Key Risk |
|---|---|---|---|---|---|
| **M0：Sanity & 特徵快取**（W2） | 完成 `when` + `related_pin` canonical role + `timing_sense` 特徵管線與快取；產出 E1/E2/E3 manifests 與防洩漏測試；於 3–5 types 鎖定 target 變換並 overfit tiny subset。 | `M0-01` ~ `M0-04` | **GO 條件**：特徵衝突 = 0；E1/E2/E3 group/pin-cap 洩漏測試 100% 通過；tiny subset 過擬合 R² > 0.999；鎖定 1 種 target 變換。否則 **STOP** 修復管線。 | CPU ~4–6 hr（含快取建立） | 逐列 Boolean/when 解析過慢；負值（4,280 rows）log 轉換數值異常。 |
| **M1：最強簡單基準**（W3） | 實作並跑完所有非神經網路基準：`bilinear LUT`（E1）、`Ridge-log`（E1/E2/E3）、`LightGBM`（E1/E2/E3）、`Ratio Scaling`（E2/E3）、`Ridge+`（E1/E2/E3）。 | `M1-01` ~ `M1-06` | **GO 條件**：所有 baseline 均於鎖定 manifests 完成並通過 metric 核對；確認 `Ridge-log` / `LightGBM` 無 NaN 或洩漏。 | CPU ~6–10 hr（Ryzen 8840U 串流／多核） | LightGBM 在 600 萬 rows 記憶體佔用過高（須用分批或直方圖模式）。 |
| **M2：核心合併與泛化（Blocks 1–2）**（W4–W6） | 跑完縮減版 L0（E1）、全量 L1 與 L2（E1/E2/E3 × 5 seeds），含 L2 權重／容量消融、E2 VT 編碼與 pin cap 消融。 | `M2-01` ~ `M2-11` | **GO 條件**：完成 L0→L1 與 L1→L2 non-inferiority 判定；確認無 reference ANN 在 E1/E2 內插勝過 `Ridge-log` 且具合理 P99RE。若 ANN 全面落後 `LightGBM`/`Ridge-log`，**STOP** 並調整論文主張再進 M3。 | GPU ~25–45 hr（RTX 3060 估計；GTX 1070 約 1.8×） | GTX 1070 Pascal 與新版 PyTorch 相容性；L1 86 types × 多 folds 總 run 數多需自動化排程。 |
| **M3：亮點 A & B（Blocks 3–4）**（W7–W8） | 在通過 gate 的層級上執行物理約束三方消融（Block 3）與 quantile + group-disjoint conformal 校準（Block 4）。 | `M3-01` ~ `M3-06` | **GO 條件**：Hard-Monotonic 之 load/corner violation rate = 0%，nominal MAE 增幅 ≤ 5%；E1 conformal coverage 達標（±1%）。若 MAE 增幅過大則切換至 soft-penalty 方案。 | GPU ~15–25 hr | Monotonic 架構收斂較慢或精度折損超標；E2 分布偏移導致 conformal 區間過寬。 |
| **M4：OpenSTA 驗證與收尾（Block 5）**（W9） | 寫回 `.lib`（golden transition）、跑 OpenSTA（`ibex`；時間夠再加 `aes`）setup/hold + CRPR、失敗模式剖析與論文圖表重建。 | `M4-01` ~ `M4-04` | **DONE 條件**：OpenSTA 0 錯誤；產出 Table 1–6 與 Fig. 1–6 可重現腳本；所有限制誠實寫入論文。 | CPU ~3–5 hr（OpenSTA + 繪圖） | `.lib` 寫回格式細節導致 OpenSTA 語法報錯；需提早用 1 個 dummy `.lib` 測試讀入。 |

---

## Compute and Data Budget

- **Estimated GPU / CPU hours（刪減後精實版）**：
  - **CPU**：約 13–21 小時（M0 特徵快取 4–6 hr + M1 全 baselines 6–10 hr + M4 OpenSTA 與圖表 3–5 hr），可於現有 Ryzen 7 PRO 8840U 筆電（14.7 GiB RAM）完成。
  - **GPU**：約 40–70 小時（M2 約 25–45 hr + M3 約 15–25 hr，以 RTX 3060 估算；若使用 GTX 1070 預估需 70–120 hr）。相較未刪減的 PLAN v4（含 L0 10,000 models、E1 雙 holdout、E3 全 39 types、E4 全量），本規劃已**節省約 50%–60% GPU 算力**。
- **Data preparation**：
  - 來源已鎖定：`asap7_nldm.parquet`（SHA-256 `79ae211cec386a170455f6fdf0d38c1043d835786408d5aa93c94a1bec855ba5`），主線 combinational delay 為 5,978,980 rows。
  - 需於 M0 一次完成特徵快取（`.parquet` / `.npy`，float32 預估 ~1.5–2.5 GiB），避免每次訓練重算 Boolean 與 `when` 狀態。
- **Biggest bottleneck**：
  1. **硬體與環境**：RTX 3060 可用時程尚未確認，GTX 1070 需確認 CUDA/PyTorch 相容性。
  2. **資料不平衡與 I/O**：AO/OA 佔 95.06% rows，L2 訓練須以記憶體安全的分批／抽樣機制處理，避免在 14.7 GiB RAM 筆電或 8 GB VRAM GPU OOM。
  3. **論文期限未鎖定**：若時程緊迫，可先以通過 gate 的單一層級（如 L1）完成 Block 3–5，再視時間補全 L2。

---

## Risks and Mitigations

| 風險 | 影響等級 | 具體緩解措施 |
|---|---|---|
| **無 reference ANN 輸給 LightGBM 或有 reference Ratio Scaling** | High | 先於 M1 取得 baseline 基準；若 ANN 輸給 LightGBM，聚焦討論「ANN 可嵌入硬性 monotonic 物理結構與多 head quantile 輸出」之差異化優勢，或誠實收窄主張；對有 reference baseline 強制標註資訊不對等。 |
| **L1→L2 合併 Gate 失敗（負遷移過大）** | Medium | 計畫已內建 non-inferiority gate：失敗即停在 L1 進入 Block 3–5，並將 L2 per-type 負遷移分析列為 RQ1 正面貢獻，不構成研究失敗。 |
| **Monotonic 硬約束導致 nominal MAE 增幅 > 5%** | Medium | Block 3 必做 Soft-Penalty-Only 消融；若硬約束折損過大，分析折損來源（load vs corner）並提供「硬 load + 軟 corner」或 soft-penalty 替代方案。 |
| **E2 分布偏移下 Conformal Coverage 失效或區間過寬** | High | E1 與 E2 分開報告，不混為一談；若 E2 失效，誠實界定 conformal 保證範圍於同分布（E1），並在 OpenSTA 以 coverage 敏感度分析呈現悲觀代價。 |
| **OpenSTA 使用 golden transition 遭審稿人質疑** | Medium | 於 Block 5 與論文限制節顯著揭露「此為 delay-only 誤差下界，未計入 slew 傳播誤差」；若時間允許於 M4 後針對 worst-case family 補作簡單 transition 敏感度檢查。 |
| **GPU 主機延遲或 GTX 1070 相容性問題** | High | M0/M1 全程可先在筆電 CPU 推進（完全不卡 GPU）；M0 結束前即於目標 GPU 跑 1 個小 type 的 PyTorch smoke test 確認環境。 |

---

## Final Checklist

- [x] Every block defends a claim（Blocks 1–5 嚴格對應 C1 與 C2，無多餘實驗）
- [x] Every anti-claim has a block that rules it out（A1–A8 皆已對應至具體 Block 與消融）
- [x] Strongest simple baseline included; information asymmetry stated（納入 `Ridge-log`、`LightGBM`、`Ratio Scaling`、`Ridge+` 並分組標示資訊不對等）
- [x] Interpolation vs extrapolation labeled（E2 的 LVT/RVT vs SLVT/SRAM、E3 的中間 size vs 端點 size 皆強制分開報告）
- [x] No test information used for tuning or features（E2 reference pin cap 規則、group-disjoint split、fit-only normalization、group-disjoint conformal calibration）
- [x] Must-run separated from nice-to-have（5 個 MUST-RUN Blocks 與 Appendix/Cut 清單界線明確）

---

## 審查修正紀錄（2026-12-03）

本計畫由 agy 依 experiment-plan skill 產生後，經 4 個獨立審查（資料洩漏、統計、EDA、程式對照）與人工核對，做了以下修正：

| 項目 | 修正 | 位置 |
|---|---|---|
| 原始 pin cap 混在 `base_other` 欄位群組（E2/E4 洩漏風險） | `related_pin_cap_ff` 不再進入 v4 特徵表，只保留為 `pin_cap_own`；pin cap 欄位出現在 pin_cap 群組外即報錯；新增測試 | `src/plan_v4_features.py`、`tests/test_plan_v4_w2.py` |
| v4 split 沒有 validation | 新增 group-level validation（見共用規範），manifest 記錄 `validation_rule` 與各 seed 的 validation 列數 | `src/plan_v4_splits.py`、`scripts/plan_v4_w2.py` |
| 全量衝突數 = 0 未驗證 | `plan_v4_w2.py` 建快取後計算全量衝突數，非 0 即 FAIL（M0-01） | `scripts/plan_v4_w2.py` |
| 近零 relative error 無底線 | 鎖定 |y_true| ≥ 1 ps（見共用規範）；`metrics.py` 尚未修改，列入 M0 | 本文件 |
| `k_vt` 來源未定義 | 校準 cell 方案（見 Block 2） | 本文件 |
| corner 約束可被 V/T 繞過 | 主線不輸入 V、T；`process_code`、V、T 移到獨立的 `pvt` 欄位群組，不再屬於 `base_other` | 本文件、`src/plan_v4_features.py` |
| L0 3 seeds 檢定力不足 | 改回 5 seeds | 本文件 |

## 審查修正紀錄（2026-12-05）

以下修訂都在任何 M1、M2 結果產生之前完成。來源是兩輪 agy 審查（四角色圓桌、紅隊），並由人工以資料查證。

| 項目 | 修正 | 位置 |
|---|---|---|
| L0 的 2,000 張清單沒有按 VT 分層（AO32 缺 LVT、AOI32 缺 SRAM） | 改從全量重抽 344 張（86 types × 4，VT、corner、rise/fall 同時平衡） | Block 1、`src/plan_v4_splits.py::l0_table_sample` |
| L0 套用 E1 整張 table validation 會讓約 10% 的 L0 表沒有訓練點 | L0 自有 20 train / 5 val 點切分，test 點與 L1/L2 相同 | Block 1 |
| L0→L1 gate 同時列出多種口徑，主判定不唯一 | 唯一主判定：86-type macro MAE 比值的 paired bootstrap 單尾 95% 上界 ≤ 1.10；其他只附報 | Block 1 |
| E2 內插 fold 部分 seed 的 validation VT 是端點 VT，訓練集只剩同側 2 個 VT | E2 一律 refit：用 validation VT 選訓練長度與超參數（MLP `best_epoch`、LightGBM `best_iteration`、Ridge `alpha`）後，以 3 個訓練 VT 重訓再評 test | 共用規範、Block 2 |
| 8 個只有 24 張表的 types 在部分 seed 沒有 validation table（以已知 23 張驗算：BUFx4f、HB1、HB3、HB4 有 seed 為 0 張） | per-type 或 per-family 訓練時，該 type 的 validation 保底 1 張 | 共用規範 |
| `Ridge-log`、`Ridge+` 遇到 4,280 列負 delay 無法取 log | 固定用 `signed_log`；跳過變異為 0 的欄位 | 共用規範 |
| `k_size` 假設各 size 同一組 (slew, load) 格點；M1 審查查證 ASAP7 的 load 軸隨 drive 等比例放大（INVx1 0.72–46 fF、INVx13 11.5–737 fF） | 改以格點序號 (i, j) 對應，同一格代表相同的 load/drive | Block 2、`src/plan_v4_baselines.py::size_scaling_predict` |
| `k_vt` 校準規則「drive 最小」會選到罕見 cell，且 OA 並列未定義 | 改為每個 family 最基本閘的最小 size（4 顆），完整格點鍵對應，只用 delay_ref ≥ 1 ps；3 組敏感度只附報 | Block 2、`experiments/plan_v4/E2_calibration_cells.json` |
| E2 各方法的資訊量只分「有／無 reference」兩層 | 分三層（無 reference；有 reference 零樣本；有 reference 加校準）並在 Table 2 分欄 | Block 2 |
| `E2_RVT` 多 1,372 列在 reference VT（LVT）沒有對應 arc | 不補值；E2 主比較只用 reference 有對應的列，無 reference 的方法另報全部列 | Block 2 |

**尚未處理、待與指導教授討論**：E2 信賴區間應改為以 cell 為單位的 cluster bootstrap（統計審查 #1）；non-inferiority 檢定改為單尾並定 L0→L2 累積上限（#3、#4；2026-12-05 起 L0→L1 gate 暫採單尾，待確認；L1→L2 是否同採 86-type bootstrap 一併確認）；hold coverage 門檻與 calibration 樣本數（#4）；E3 的 AO/OA 僅 4 個內插 folds，結果標為探索性（#5）；OpenSTA 驗證需區分 E1 與 E2 模型產生的 `.lib`，並揭露 golden transition 只給出誤差下界（EDA #4）；E4 附錄 leave-TT-out 的 reference 改用 FF/SS 並停用 pin cap（洩漏 #2）。
