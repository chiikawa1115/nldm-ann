> 來源：Fable 子代理唯讀審查（2026-12-16），依 Opus 摘要與原始檔核對產出。內容為審查意見，**不是使用者決定**；
> 已定案前提：macro R²、範圍=ASAP7 跨 VT、Ridge+ 未決。事實與推測已由審查者分開標示，採用前請回原始檔核對。

# 審查報告：E2 與 M2 的實驗設計能否公平、有統計力地回答研究問題

- 日期：2026-12-16。唯讀審查，沒有改動任何專案檔，也沒有執行程式或測試。
- 已定案前提照單全收：R² 一律 macro R²；E2（ASAP7 跨 VT）唯一必做；M1-05 Ridge+ 定義不代選。
- 標記：**[事實]** 是我回原始檔核對過的；**[推測]** 是我的推論，沒有實跑驗證。
- 路徑相對於 `C:\Users\ruru8\claude_project\nldm_ann\`。REV = `docs/PLAN_v4_REVISION_2026-12-11.md`，EPLAN = `docs/experiment-plan/EXPERIMENT_PLAN.md`，M1RES = `docs/RESULTS_PLAN_v4_M1_BASELINES_ANALYSIS_2026-12-11.md`。
- 限制：筆電沒有 M1 預測檔（在桌機 F 槽），所以凡是需要逐 cell 數值的檢查，我只能列為待跑項目。

## 總評

設計的骨架是對的（Tier 分級、refit、校準 cell 事前鎖定、test 不參與選擇），但現在直接開跑 M2 會得到三個無法辯護的數字：

1. 「調參前」的 MLP 是未收斂的模型，調參改善會被灌水。
2. MLP 的 E2 分數是 `all` scope，基準主表是 `primary` scope，而且 MLP 不存預測，事後補不回來。
3. H-3 寫「有 reference 的 MLP 與 `vt_ratio` 同 Tier 比較」，但零校準的 M2-REF 是 Tier 2，`vt_ratio` 是 Tier 3，兩者不同 Tier。

這三項都要在任何 M2 test 結果出現之前修掉。統計面則要接受一個事實：VT 軸上只有 4 個點，論文只能做描述性的逐折陳述，不能做跨 VT 的推論。

必改項目共 9 條：1-1、2-1、2-2、2-3、3-1、3-2、4-1、5-1、5-2。

---

## 1. leave-one-VT-out 只有 4 折、有效 n=2，結論能撐到哪裡

### 1-1【必改】推論單位是 VT 折，不是 seed，也不是 cell

**[事實]**
- E2 只有 4 折，每個 regime 2 折（EPLAN L147）。
- Ridge／LGBM 的結果只透過 validation VT 依賴 seed，同一個 validation VT 的 seed 共用一次計算（`scripts/plan_v4_m1.py:324-330`）。validation VT 只有 2 個候選（`src/plan_v4_splits.py:171-176`），所以每折只有 2 個相異結果（`experiments/plan_v4/m1/summary.md` L4）。
- summary 的 `macro_MAE_sd` 仍以 5 個 seed 計算（`plan_v4_m1.py:546-549`）。例：lgbm 內插 sd 0.0009、外插 sd 1.9189（summary.md L15–16），反映的只是 validation VT 的二選一。
- EPLAN L164 仍規定以（seed × fold）配對做 95% CI。

**[推測]**
- 每個 regime 只有 2 折時，任何跨折的檢定都沒有檢定力。4 折全部同號時，精確符號檢定的雙尾 p 最小也只有 0.125。
- cell 層級的 paired bootstrap（REV §B-3）回答的是「在這一個留出 VT 上，換一批 cell 結論會不會變」，不是「換一個 VT 結論會不會變」。163 個 cell 的 CI 會很窄，容易被誤讀成跨 VT 的顯著性。
- 同一 type 的不同 size 高度相關，以 cell 為抽樣單位會低估變異。

**修法**
1. 主表以四個 VT 折分欄為主體（REV §B-3 已採），內插／外插平均只當輔助欄，並註明「各為 2 折的算術平均」。
2. 每折內報「方法 A − 方法 B」的配對差與 95% bootstrap CI。抽樣單位用 topology type（86 群）做 cluster bootstrap，cell 層級（163）的結果並列當敏感度。
3. 論文明寫：CI 以該留出 VT 為條件，不代表跨 VT 的不確定性。
4. 廢除 EPLAN L164 的（seed × fold）t-CI，改寫成上述規則。這條要在 M2 test 結果之前寫進 EPLAN。
5. MLP 的 seed 變異拆兩欄：同一 validation VT 內的初始化變異、兩個 validation VT 之間的差。不要合成一個 SD。

**可以寫的句子**：「在 ASAP7 的四個 VT 逐一留出時，方法 X 在 4 折中有 k 折的 macro MAE 低於方法 Y，各折配對差的 95% CI 為…」。

**不可以寫的句子**：「顯著優於」「可泛化到未見 VT」「外插比內插難」（見 1-2）。

### 1-2【建議】「內插／外插」的平均幾乎由 SRAM 一折決定

**[事實]**（M1RES 表 4.2；我用四折數字重算，與 summary.md 的 regime 平均吻合）

| 方法 | LVT（內插） | RVT（內插） | SLVT（外插） | SRAM（外插） |
|---|---|---|---|---|
| `ridge_log_quad` | 7.57 | 9.41 | 8.19 | 19.10 |
| `lgbm` | 19.24 | 19.23 | 11.11 | 30.93 |
| `vt_ratio` | 3.10 | 3.85 | 5.12 | 6.55 |

`ridge_log_quad` 的 SLVT（外插）比 RVT（內插）還好。

**[事實]** M1RES 表 4.4 的 `k_vt`：SRAM 對 RVT 的比值，`cell_fall` 為 1.24–1.49，`cell_rise` 為 1.15–1.24；其他折的 rise／fall 差距小得多。

**[推測]**
- 「外插較難」這個結論其實只有 SRAM 一個樣本，SRAM 的 rise／fall 不對稱也顯示它不只是「再高一階的 Vth」。
- `vt_ordinal` 的等距假設在 SRAM 折先天不成立。這是資訊缺口，不是模型弱：沒有校準資料時，任何 Tier 1／2 方法都無從得知 RVT→SRAM 的步長。

**修法**
- 文字只做逐折描述，不對 regime 下一般化結論。
- 限制章節寫明 ASAP7 四種 VT 的物理差異尚未查證（Clark 2016 §6 未讀）。
- 用表 4.4 的 `k_vt` 對數值畫一張「VT 步長是否等距」的圖，作為 Tier 1 在 SRAM 折表現差的解釋。

### 1-3【建議】事前判準（REV §H-3）要量化並在跑之前鎖定

**[事實]** §H-3 的「持平或更好」「勝過」沒有數值定義，也還沒寫進 EPLAN。

**修法**：在 M2 test 之前寫入 EPLAN，逐折定義，並寫死「幾折成立才算數」。
- 勝：配對差的 95% CI 上界 < 0。
- 持平：MAE 比值的 95% CI 上界 ≤ 1.10（沿用 EPLAN L136 既有的 1.10 慣例）。
- 門檻的實際數值由使用者定，重點是事前定。

---

## 2. 三層比較是否公平

### 2-1【必改】scope 不對等：MLP 是 `all`，基準主表是 `primary`，而且 MLP 不存預測

**[事實]**
- 基準的 E2 主表是 `primary`：163 cells × reference 有對應的列（`plan_v4_m1.py:155-157`、EPLAN L160）。
- MLP 的 test 是留出 VT 中所選 type 的全部列（`src/plan_v4_train.py:391`、`:538-560`）。
- MLP 只輸出 `model.pt`、`metrics.json`、`config.json`（`:626-643`），per-cell 表在 `:553` 被丟掉。
- scope 會改變數字：`ridge_log_quad` 的 `all` 是 8.83／14.07，`primary` 是 8.49／13.64（summary.md L39–44），差 3–4%。
- repo 沒有把 86 個 per-type run 合成全域 macro 的彙總器（digest_code §4-6；我沒有另外 grep 驗證）。

**[推測]** 現況下 MLP 的數字不能放進主表，也做不了 1-1 的配對 bootstrap。重新推論的成本高於現在補程式。

**修法**（M2-05 開跑前完成）
1. 訓練器存 test 預測，格式與 M1 的 `.npz` 相同（列索引加 `y_pred`）。
2. 寫彙總器：把同一（折、seed）的 86 個 type 預測拼回全域，呼叫 M1 的 `Scopes.masks` 取 `primary`／`all`／`common_ratio_sensitivity`，再用同一個 `micro_macro_metrics_v4` 計分。
3. 加斷言：MLP 與基準在 `primary` 的列數、cell 數逐折相等。

### 2-2【必改】Tier 2 是空的，H-3 的「同 Tier」比較實際上跨了 Tier

**[事實]**
- Tier 2 現有方法為零：M1-05 未定，「照抄 reference」沒跑，M2-REF 沒程式。
- REV §H-3 與 §H-2 第 3 項寫「有 reference 的 MLP（與 `vt_ratio` 同 Tier 比較）」，但 §B-3 的表把零校準的 reference-MLP 放 Tier 2，`vt_ratio` 放 Tier 3。

**[推測]** 會出現兩種不公平：
- Tier 2 的 MLP 只對上「照抄」，必勝而沒有資訊量。
- 拿 Tier 2 的 MLP 去比 Tier 3 的 `vt_ratio`，MLP 少了校準資訊，輸了不代表方法差，贏了才有意義。

**修法**
1. M2-REF 事前拆成兩個變體並寫死規格：
   - REF-T2：零校準，只吃 reference VT 同格點的 delay。
   - REF-T3：另外使用同樣 4 顆校準 cell 的留出 VT 資料。怎麼用要事前定，例如把 `k_vt` 當輸入特徵，或預測相對於 `k_vt × delay_ref` 的殘差。
2. 「勝／持平」只在同 Tier 內宣稱。跨 Tier 只報差距，寫成「不特性化任何新 VT cell 的代價是 X ps」。
3. Tier 2 至少要有一個非 ANN 的學習式對手。這與 M1-05 連動，我不代選，只列對 E2 設計的影響：

| M1-05 選項 | 落在哪一 Tier | 對 E2 主表的影響 |
|---|---|---|
| (i) 高次 PRR | Tier 1 | Tier 1 多一個對手；Tier 2 仍只有「照抄」，REF-T2 沒有學習式對手 |
| (ii) PRR＋PRED | Tier 2 | 補上 Tier 2；Tang 2025 全文未讀，定義有風險 |
| (iii) LIBMixer reference residual | Tier 2 | 補上 Tier 2，也最常被拿來比；§4.1.3 待重讀 |
| (iv) 不做 | — | 最省；Tier 2 的 ANN 結論只能寫成「相對於照抄」，力道最弱 |

另有一個不屬於 M1-05 的免費對照可補 Tier 2，見 6-3。

### 2-3【必改】「無 reference」的定義要改寫，否則 Tier 1 的賣點站不住

**[事實]** E2 以 VT 分組，同一個 `cell_base` 在 3 個訓練 VT 的完整 delay 表都在訓練集裡（`plan_v4_splits.py:147-148`；`cell_base` 不含 VT 後綴）。Tier 1 的模型又是每個 type 一個。

**[推測]**
- Tier 1 並不是「沒看過這顆 cell 的表」，而是「推論時不把 reference 表當輸入」。資訊已經在權重裡。
- Tier 1 與 Tier 2 的差別是參數化方式，不是資訊量。`ridge_log_quad` 8.49 對 `vt_ratio` 3.47 的差距，一部分來自表達力，一部分來自校準資訊。
- 論文若寫「ANN 不需要 reference library」，口試會被問：訓練時不是用了三份嗎？

**修法**
- Tier 1 改名為「推論時不輸入 reference 表」，並明寫訓練集含同 cell 在其他 VT 的表。
- Tier 1 的實務價值改寫成部署面：推論不需要查另一份 lib、模型可獨立交付。不要寫成資訊面的優勢。

### 2-4【已修，但要補文件與驗收】訓練 VT 數（2 對 3）

**[事實]**
- 訓練器已實作 E2 兩段式 refit：`plan_v4_train.py:382`、`:484-534`，test 只用第二段模型。規則與 M1 相同（`plan_v4_m1.py:382-384`、`:425-430`），都是單一 validation VT 選設定後用 3 個 VT 重訓（EPLAN L115）。
- REV §B-2 L94–96 仍寫「沒有重訓」，並建議 epoch 取「各驗證折最佳 epoch 的中位數」。實作是同 seed 的 `best_epoch`（`:487`）。

**判斷**：維持實作。它與基準的規則對等；改成中位數反而要重跑 M1 才對等。

**修法**
- 在 REV §B-2 加註「已實作，以 EPLAN L115 為準」。
- 桌機冒煙測試（`docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` L252–263）是否已跑，查不到紀錄，M2-05 前要補。

**[推測]** 殘餘的不對等有兩點，揭露即可：
- 第二段資料多 50%，同樣 epoch 數等於多 50% 次更新。LightGBM 的 `best_iteration` 有同樣性質。
- 內插折有部分 seed 的第一段是外插任務（EPLAN L115 自己指出），選到的 `best_epoch` 會偏早。

### 2-5【建議】調參預算與選模指標

**[事實]**
- Ridge 有 10 個 α（`src/plan_v4_baselines.py:161`，上界 1e1）。
- LGBM 有 4 組設定、最多 5000 輪、耐心 100（`:225`、`:234-235`）。
- MLP 規劃 40＋6 組（REV §D-5）。
- 基準每個 type 各自選設定；MLP 是 8 個代表 type 選一組套用 86 個 type。
- MLP 早停看 z 空間的 validation MSE（`plan_v4_train.py:292`），基準看 validation macro MAE。

**修法**
1. 從 M1 既有的 `per_type` 紀錄統計兩個數字：α 選到邊界（1e-8 或 1e1）的 type 數、`best_iteration == 5000` 的 type 數。不用重跑。有撞邊界才補跑。
2. 對等表除了「設定數」，加一欄「選擇粒度」（per-type 或全域）與「選模指標」。
3. LGBM 是否補 random search（REV §F-9）由使用者決定。我的判斷：它不影響 E2 的結論，理由見下一條。

**[推測]** lgbm 在 E2 是結構性失效，不是調參不足，所以「MLP 勝 lgbm」沒有證據力。LVT 折 19.2354、RVT 折 19.2340 幾乎相同（M1RES 表 4.2），最簡單的解釋是樹模型把留出 VT 併入相鄰 VT 的葉節點，等於照抄相鄰 VT，兩折誤差都是 |LVT − RVT|。

**修法**
- H-3 的 Tier 1 判準只留 `ridge_log_quad` 當對手。lgbm 留在表中當「樹模型無法沿 VT 軸內外插」的示例。
- 上述解釋要用桌機的預測檔驗證（lgbm 預測是否等於同格點的相鄰 VT 值）後才能寫進論文。

### 2-6【建議】HPO 的洩漏邊界

**[事實]**
- REV §D-4 的 H1 在 E1 上搜尋，取前 5 名進 H2。E1 的訓練與驗證資料含全部 4 個 VT。
- REV §H-2 第 4 項寫「調參以 E2 為主、E1 為輔」，與 §D-4 的流程相反。

**[推測]**
- 候選名單由含留出 VT 的資料決定，屬於輕微的間接洩漏。E1 是表內內插，偏好高容量，與跨 VT 需要的平滑性也不一致。
- 若日後想改成「四個外層折共用一組設定」而跨外層折彙總內層分數，留出 VT 的標籤會以別折的訓練或驗證資料身分參與選擇，這是洩漏。

**修法**
- 首選：H1 直接在 E2 的內層驗證上搜尋（`--no-test`，不需要 refit），每個外層折各自選。
- 若算力不允許，保留現行流程，但論文明寫候選名單來自 E1。
- 明文禁止跨外層折彙總選參。
- 加一條事前規則：內層分數與預設差距 < 2% 時用預設（沿用 M0-03 的 2% 平手慣例）。6 組設定 × 2 個內層值的選擇雜訊很大，沒有這條會選到雜訊。

---

## 3. 調參前預設值：200 epochs 未收斂對「調參前後對照」的影響

### 3-1【必改】現行預設是已知未收斂的設定

**[事實]**
- REV §D-1 把「調參前」鎖為 128-128-64、lr 1e-3、wd 1e-5、`micro_batch` 8192、`patience` 20，沒有寫 epochs。CLI 預設 epochs 是 200（`plan_v4_train.py:341-343`、`:670-672`）。
- 同一組設定在 M0-03 第一次試跑時，15 個 run 有 14 個 `best_epoch` 落在 193–200，原因是每個 epoch 只更新 1–4 次參數（DESKTOP_PIPELINE L342–344）。
- M0-03r 改成 3000 epochs／patience 150／batch 1024 後 15/15 收斂，`best_epoch` 範圍 167–1869（`experiments/plan_v4/m0/M0-03r/summary.md` L6、L45）。
- 同樣的架構、lr、wd，只差訓練預算：zscore 的 5-type validation macro MAE 從 4.1645 ps 降到 1.4389 ps（同檔 L63）。
- zscore 是在 3000／150／1024 這組預算下鎖定的（EPLAN L111）。在 200／20／8192 下它是三種變換中最差的（同檔 L61–65）。

**[推測]**
- 用現行預設當「調參前」，對照表量到的主要是「有沒有訓練完」，不是超參數的價值。改善幅度可能被放大到 2–3 倍，口試一問就垮。
- REV §D-2 的搜尋空間不含 epochs／patience，但含 batch size。在 200 epochs 上限下，搜尋會選小 batch、高 lr 來補訓練量，選到的設定是預算的產物。
- E2 的 refit 沿用第一段的 `best_epoch`。第一段若在 200 撞頂，第二段也跟著訓練不足，E2 主表的 MLP 會被系統性低估。

**修法**
1. 「調參前」改鎖為 M0-03r 的整組設定：128-128-64、lr 1e-3、wd 1e-5、batch 1024、epochs 3000、patience 150。理由可事前辯護：這是鎖定 target 變換時用的同一組設定，也是唯一有收斂證據的設定。
2. 沿用 M0-03r 的收斂規則：`epochs_run` < 上限才算收斂。預設與調參後都適用。論文報撞頂的 run 數；撞頂的 run 不得進主表，要加大上限重跑。
3. 預設與調參後用同一個 epochs 上限與 patience，batch size 的候選加入 1024。
4. H0 計時試跑改用這組預算重估時間。REV §D-4 的 12–22 小時是以 M0-03r 的 15 個 E1 小 type run 外推，沒有涵蓋 74 萬列的大 type 和 E2 的兩段訓練，很可能低估。

### 3-2【必改】對照表要多一列，把「訓練量」與「超參數」分開

**修法**：調參前後對照表列三列，同 seed、同 manifest。

| 列 | 內容 | 用途 |
|---|---|---|
| A | 舊預設 200／20／8192，只跑 1 seed | 附註，說明為何不採用；可省略 |
| B | 收斂的預設（3-1 第 1 項） | 「調參前」 |
| C | 調參後 | 「調參後」 |

「調參帶來的改善」只定義為 B→C。若 B→C 的改善落在 seed 變異內，照實寫「預設已接近最佳」，這也是有效結論。

### 3-3【可延後】選模指標

早停用 validation MSE、HPO 目標用 validation macro MAE（REV §D-2），兩者不同但都不碰 test。論文揭露即可，不必改程式。

---

## 4. macro 的平均單位怎麼定死

### 4-1【必改】在 M2 test 之前把下列規則寫進 EPLAN

**[事實]**
- 現行 macro 以 `cell_base` 分組等權，R² 為 NaN 的 cell 用 `skipna` 略過（`src/plan_v4_metrics.py:93-111`）。
- summary 的順序是：折內 cell-macro → 同 seed 內對折平均 → 對 seed 平均（`plan_v4_m1.py:541-550`）。
- 其他口徑散見各處：EPLAN L136 的 gate 用 86-type 等權；M0-03r 用 5-type 平均；E3 因平均方式不同而名次翻轉（REV §C-2）。
- MLP 每個 type 一個 run，`metrics.json` 的 macro 只涵蓋該 type 的 cell。

**修法**：E2 主表的規則建議如下。

1. **分組單位**：`cell_base`，scope 為 `primary`（163 cells）。一個 cell 的指標把該折留出 VT 的所有 corner、arc、rise/fall、格點合併計算。
2. **計算路徑**：一律從合併後的預測重算（見 2-1）。不得用 per-type macro 加權還原，因為 R² 有 NaN 時還原不精確。
3. **順序**：折內對 cell 等權 → 每折先對 5 個 seed 平均，這就是主表四欄的數字 → regime 欄是 2 折的算術平均。
4. **不得**跨折合併 cell 後再平均，也不得用列數加權。
5. **NaN 與 cell 集合**：所有方法用同一組 cell（取交集）。R² 為 NaN 的 cell 數與 R² < 0 的 cell 數逐折列在附錄。
6. **穩健性附表**：同一批預測另算「86 個 type 等權」（先對 type 內 cell 平均）。若名次與主表不同，要在正文提到。E3 已經發生過翻轉，E2 要預先防。
7. **E1**：同樣以 cell 等權、167 cells、5 seeds 平均。L0 相關的 type 等權口徑只留在附錄。

**[推測]** 167 個 cell 分屬 86 個 type，cell 等權會讓 size 多的 type（INV、BUF 等）權重較高。這是選 cell 當單位的已知代價，寫進限制即可，不需要改單位。

### 4-2【建議】macro R² 在 E2 的鑑別力很低，要讓讀者知道

**[事實]** lgbm 在 E2 內插的 macro MAE 是 19.23 ps，macro R² 仍有 0.862；`vt_ratio` 是 0.994（summary.md L16、L56）。

**[推測]** 一個 cell 的 SS_tot 涵蓋三個 corner 與整個 slew／load 範圍，數值很大，所以平均誤差十幾 ps 的方法 R² 仍接近 0.9。

**修法**：不改口徑。論文寫明分組定義，結論以 macro MAE 與 P99RE 為主，R² 只當輔助。REV §C-4 已是這個立場。

---

## 5. 最強對手是「一個乘法」時，ANN 的貢獻怎麼定位

### 5-1【必改】先量出乘法之外還剩多少空間，再決定投入 M2-REF

**[事實]**
- `vt_ratio` 用 4 顆校準 cell 得到 3.47／5.84 ps。校準加到每 family 2 顆（共 8 顆）只降到 3.22／5.25（summary.md L53–60；這兩組的 scope 都是 `common_ratio_sensitivity`，可互比）。
- 24 組 `k_vt` 在 family 之間差異很小，主要隨 corner 與 rise/fall 變動（M1RES 表 4.4）。

**[推測]**
- 「每組一個常數比值」的假設本身有一個誤差地板，大約 3 ps（內插）與 5 ps（外插）。再多校準 cell 也降不下去。
- 這個地板就是 ANN 唯一能貢獻的空間：比值隨 cell、arc、slew、load 的變化。

**修法**：只用 CPU 與 M1 既有資料，在 M2-REF 設計定案前跑三個 oracle 上限。這三個數字用了 test 標籤，只能當上限參考，不是方法。

1. 每組 oracle `k`：用全部 test cell 估中位數，代表常數比值的極限。
2. 每張表一個 oracle `k`：代表「比值不隨 slew／load 變」的極限。
3. 每個格點序號一個 `k`：代表表內形狀修正的極限。

三者的落差直接告訴你 ANN 該學什麼，也告訴你值不值得做。若第 1 項已接近 3.47，就表示 4 顆 cell 已把常數比值用盡，ANN 必須靠形狀修正才能贏。

### 5-2【必改】ANN 的主張改成三個可以輸也說得通的問題

**修法**：論文的 E2 敘事事前定為下列三問，每一問都有明確對手與指標。

1. **零校準的代價（Tier 2）**：不特性化任何新 VT 的 cell 時，REF-T2 與 `vt_ratio`（Tier 3）差多少 ps。對照是「照抄 reference」與 6-3 的非 ANN 版本。這一問不要求贏 `vt_ratio`，要求的是量化差距。
2. **同資訊下的增益（Tier 3）**：REF-T3 與 `vt_ratio` 用同樣 4 顆校準 cell，逐折配對差與 CI。這是唯一可以宣稱「勝過乘法」的地方。
3. **尾端誤差**：`vt_ratio` 的 macro P99RE 在外插是 127%，SLVT 折 219.56%（summary.md L55、M1RES 表 4.2）。P99RE 事前列為次要指標。ANN 若平均持平但尾端明顯較好，是站得住的貢獻。

**輸的情況也要事前寫好**（REV §H-3 只有一句）：REF-T3 輸給 `vt_ratio` 時，結論是「跨 VT 的 delay 變化在 ASAP7 上幾乎可由每組一個比值描述，學習式模型的增益上限為 X ps（由 5-1 的 oracle 給出）」。這是有量化依據的負結果，比「互補」更站得住。

### 5-3【建議】校準成本曲線

**修法**：橫軸為校準 cell 數（0、1、4、8、12），縱軸為 macro MAE，畫 `vt_ratio` 與 REF-T3 兩條線。現成的敏感度變體已提供 `vt_ratio` 的 1、4、8 顆（summary.md L53–62）。

**[推測]** 這張圖把問題從「誰贏」改成「同樣的特性化成本下誰準」，是實務上最有說服力的呈現。

**注意**：校準 cell 組合必須沿用 `E2_calibration_cells.json` 已鎖定的那幾組，不可新挑。各變體的校準 cell 不同，評分要統一用 `common_ratio_sensitivity`（155 cells）。

### 5-4【建議】不要寫的定位

- 「ANN 不需要 reference library」：見 2-3。
- 「ANN 優於業界做法」：除非 5-2 第 2 問在 4 折都成立。
- 「ANN 在外插更穩健」：外插只有 2 折，而且 Tier 3 在 SLVT／SRAM 折已看過該 VT 的校準 cell，實際是同 VT 內跨 cell 遷移（EPLAN L159）。

---

## 6. 還缺哪些消融或對照

依優先順序排列。

| # | 項目 | 嚴重度 | 目的 | 成本 |
|---|---|---|---|---|
| 6-1 | 「照抄 reference 表」（k=1），進 Tier 2 | 必改 | Tier 2 的下限；同時驗證 2-5 的 lgbm 解釋 | CPU 數分鐘，REV §C-3 已建議 |
| 6-2 | 三個 oracle 比值上限（見 5-1） | 必改 | 量出乘法之外的空間 | CPU，不需訓練 |
| 6-3 | 零校準的比值外推：用訓練 VT 對 reference 的比值，在 log 域對 `vt_ordinal` 做線性內外插，得到留出 VT 的 `k` | 建議 | Tier 2 的非 ANN「乘法」對手；與 `vt_ratio` 的差就是校準資訊的價值 | CPU |
| 6-4 | REF-MLP 的目標參數化：預測絕對 delay、比值、log 比值殘差 | 建議 | 分開「有 reference 輸入」與「比值參數化」兩個效果 | 3 組 × 1–3 seeds |
| 6-5 | Tier 3 的線性對照：對 `k_vt × delay_ref` 的殘差做線性修正 | 建議 | 回答「一定要 ANN 嗎，線性修正夠不夠」 | CPU |
| 6-6 | VT 編碼消融改為三組：不給 VT 特徵、`vt_ordinal`、由校準估出的 VT 比值（Tier 3） | 建議 | 取代 M2-07 的 one-hot 負對照 | 1–3 seeds |
| 6-7 | refit 的效果：同一 run 的第一段（2 VT）與第二段（3 VT）都評 test | 可延後 | 量化 2-4 的修正有多大 | 只多一次推論，要改程式 |
| 6-8 | reference VT 的選擇：SLVT 折改用 LVT（最近鄰）當 reference | 可延後 | SLVT 折的 reference 是 RVT，隔了兩階，其他折都隔一階 | 重算 `vt_ratio` 與 REF-MLP 一折 |
| 6-9 | 逐 corner、逐 rise/fall、逐 family 的誤差分解 | 建議 | `k_vt` 隨 corner 與 rise/fall 變動明顯，ANN 的增益可能集中在特定子群 | 只需彙總 |
| 6-10 | 參數量與推論成本對照表 | 可延後 | 86 個 MLP 的總參數量對比 24 個比值 | 只需統計 |

補充說明：
- **6-5 與 M1-05 選項 (iii) 的定義重疊**。若使用者選 (iii)，這條就由 M1-05 涵蓋，不必重做。我不代選。
- **6-6 [推測]**：留出 VT 的 one-hot 欄在訓練時恆為 0，測試時才為 1。模型沒學過那一欄，失敗是設計造成的，資訊量很低。常數欄的標準化行為我沒有核對程式。
- **6-3 的限制**：SRAM 折只能從 SLVT、LVT、RVT 的步長外推，預期會差（見 1-2）。這正好量化「沒有校準就不知道步長」。

---

## 附：需要同步修正的文件（都在 M2 test 之前）

| 文件 | 要改什麼 | 對應條目 |
|---|---|---|
| EPLAN L164 | E2 統計方法 | 1-1 |
| EPLAN 共用規範 | macro 單位與順序、macro R² 規則 | 4-1 |
| EPLAN Block 2 Success criterion | H-3 判準量化；Tier 1 對手只留 `ridge_log_quad` | 1-3、2-5 |
| REV §B-2 | 註記 refit 已實作、epoch 規則以 EPLAN L115 為準 | 2-4 |
| REV §D-1、§D-2、§D-4 | 預設值補上 epochs／patience／batch；搜尋空間；時間預算 | 3-1 |
| REV §H-3、§B-3 | M2-REF 拆成 REF-T2 與 REF-T3 | 2-2 |

## 我沒有查證的部分

- 桌機上的 M1 預測檔與 `per_type` 紀錄：α 撞邊界、`best_iteration` 撞頂、lgbm 是否等於照抄相鄰 VT，都要在桌機確認。
- M1RES 表 4.2、4.4 是 agy 撰寫的二手整理。四折數字我只用 regime 平均反推核對過（吻合），沒有對 `summary.json` 逐位比對。
- 5-1 的誤差地板、3-1 的時間低估、2-5 的 lgbm 機制都是推測。
- ASAP7 四種 VT 的物理差異。
