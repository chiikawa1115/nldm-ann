# Ridge+（LIBMixer 式，本研究改編）實作規格 — M1-05

> 狀態：草稿（2026-12-17）。依據為 LIBMixer（ASP-DAC 2025）PDF 的文字抽取、四份精讀摘要、一份實作規劃與一份獨立審查。**撰寫過程沒有執行任何專案程式，也沒有人工開 PDF 核對圖表。**
> 標記：〔原文〕＝LIBMixer 直接寫明；〔詮釋〕＝本專案的選擇或推論；〔待確認〕＝見第 6 節。

---

## 1. 目的與範圍

- **任務**：M1-05，Tier 2 對照組「LIBMixer 式 Ridge+」。
- **實驗**：只跑 E2（ASAP7 跨 VT，4 折 leave-one-VT-out）。E1、E3 不跑。
- **資訊層級**：Tier 2，即使用目標 cell 在 reference VT 的 delay 表，但留出 VT 不用任何樣本（零校準）。
- **專班範圍**：只做 delay、只做一個主版本加必要的敏感度比較；不重現 LIBMixer 本體（Mixer 網路），也不另跑 LIBMixer 原版 Ridge（線性 min-max、無殘差），除非使用者另行決定（見 6.1）。
- **定位**：本研究的 Ridge+ 只能稱為「依 LIBMixer 文字定義改編」，不是重現。

---

## 2. LIBMixer 對 Ridge+ 的描述（只列原文寫明者）

### 2.1 Ridge+ 本身

| 項目 | 原文內容 | 位置 |
|---|---|---|
| 定義 | `we also propose the Ridge+ model, which applies log normalization and residual connections to the Ridge model.` 只有這一句。 | §4.1.3 |
| Ridge 來源 | Ridge 指 Klemme et al. [6]（ICCAD 2020）；前人工作用線性 min-max 正規化。 | §4.1.3、§1 |
| log 正規化理由 | LUT 輸入間距逐漸變寬、近似 power distribution；log 讓尺度較均勻。屬 preprocessing。 | §4.1.3 |
| 消融結果 | Ridge+ 一般優於 Ridge，MAPE 最多降 8.21%p；leakage 變差，作者歸因於 leakage 為零維資料。log 與 residual 沒有分開消融。 | §4.2.1 |
| 訓練時間 | 列出 Ridge／Ridge+ 的「每 epoch」訓練與驗證時間（1.4–681.6 s／1.9–689.5 s）。 | §4.1.3 末 |
| 公式 | **原文無 Ridge+ 公式、無虛擬碼**（非辨識失敗）。 | — |

### 2.2 LIBMixer 本體中可對照的部分

- **residual**〔原文〕：mixing layers 的輸出學「與 reference 值的差」，最終預測＝輸出＋存起來的 reference 值（§3.2）；§3.2.1 稱之為 `additional residual connection`，與 §4.2.1 標題用詞相同。
- **輸入**〔原文〕：目標 PVT 條件＋一份 foundry 提供的 reference library（Fig. 2 caption）；Fig. 1 圖內標籤有 `Select 1 Corner`。推論時不需目標條件的樣本。
- **損失**〔原文〕：MSE，式 (1) 結構為 L = (1/N) Σ (F(x_i;θ) − y_i)²。各抽取版本對式 (1) 的辨識程度不一，**符號細節須對照 PDF**；式 (1) 看不出殘差或 log 所在的域。
- **Fig. 2**（使用者 2026-12-17 人工對照 PDF 第 3 頁）：PVT 與 reference library 同為輸入；reference 值在 prediction 前一步才加回去（殘差連接）；殘差分支經過 2D batch normalization（屬 LIBMixer 網路本體，線性 Ridge+ 沒有這一步，論文列為差異）。因此 LIBMixer 本體相當於「輸入含 reference＋輸出加回 reference」。**Ridge+ 是否同樣把 reference 當輸入，原文仍未寫**；殘差所在的域圖上也看不出來。
- **Table 5**（使用者 2026-12-17 人工核對）：Timing 欄 MAPE 1.77／0.24／0.11、R² 0.3870／0.8516／0.9967 與上列一致。

### 2.3 實驗設定（與比較相關者）

- PVT：Φg 4.250–4.450 eV、步距 0.005（41 值）× Vdd 0.55–0.75 V（5 值）× T {−50, 0, 25, 75, 125} °C，共 1025 組；train／val／test＝800／180／45（Table 3、§4.1.2）。
- 測試集：Φg∈{4.25, 4.30, 4.35, 4.40, 4.45} × V∈{0.55, 0.65, 0.75} × T∈{−50, 25, 125}，原文稱 `covering extreme PVT corners`。
- 資料：BSIM-CMG＋SiliconSmart 自行特性化的 ASAP7 198 cells（含 SEQ）。
- Table 5（文字抽取後逐欄對位，**數值須對照 PDF**）：Timing 欄 MAPE Ridge／Ridge+／Ours＝1.77／0.24／0.11，R²＝0.3870／0.8516／0.9967。

### 2.4 原文沒有寫的事（不可引用為 LIBMixer 的做法）

殘差在 log 域或線性域相減；log 的確切形式（底數、平移、逐表或全域、是否再縮放）；Ridge／Ridge+ 的輸入特徵、是否含 reference 值、是否用多項式特徵（全文無 polynomial 字樣）；α 的值與選法；求解方式（「每 epoch」只暗示迭代訓練，屬推測）；模型粒度（只知依 data type 分開訓練）；reference 選哪個 corner、是否也在 1025 組內或作為訓練目標；R² 的聚合方式；Table 5 Timing 欄是否混入 transition 與 constraint。Table 4 的 weight decay 1e-5 列在「Model and training parameters」，不能引用為 Ridge 的 α。

---

## 3. 本專案的實作定義〔全節皆為詮釋〕

以 EXPERIMENT_PLAN S15 擬定版為基礎，並已納入第 7 節審查修正。標「開關」者為主版本待使用者鎖定的選項（第 6.1 節），**必須在看任何 test 分數前鎖定**。

### 3.1 符號與 reference

- `signed_log(y) = sign(y)·log1p(|y|)`，單位 ps（2026-12-05 已鎖定）。delay 只有數 ps 時，殘差不是純比值的 log，論文提一句即可。
- `y_ref`：同一點（`POINT_KEY` 10 欄：cell_base、corner、arc 欄位、slew、load）在 `manifest["reference_vt"]` 的 delay，以 `reference_values()` 取得。corner 在鍵內，故每個 cell 有 FF／TT／SS 三張 reference 表。
- reference VT：RVT；留出 RVT 時為 LVT（`e2_manifests` 已寫死）。reference VT 永遠是訓練 VT，`validation_vt()` 也不會選它。程式開頭 assert `reference_vt ≠ heldout_vt` 且 `≠ validation_vt`。

### 3.2 目標、特徵、域

- **目標**：`r = signed_log(y) − signed_log(y_ref)`，殘差在 signed_log 域（開關 1：殘差域）。
- **特徵**：`select_columns(groups, manifest)` 的 E2 欄位（base_other＋arc＋ordinal 含 `vt_ordinal`＋`manifest["pin_cap_feature"]`），另加 `slog_ref = signed_log(y_ref)`（開關 2：是否加 reference 輸入），再經 `ridge_design(..., "quad")`；`slog_ref` 作為「其他欄」會與 5 個 log 項相乘。`vt_ordinal` 編碼 SLVT=0、LVT=1、RVT=2、SRAM=3（審查者已於 `plan_v4_features.py` 第 56 行確認）。
- **正規化**：特徵逐欄 z-score（只用擬合列，零變異欄丟棄），目標只減均值，皆由現有 `RidgeFit` 完成。以「signed_log＋z-score」對應原文的「log normalization」，原文無公式。
- **重要的代數關係（審查者指出，未實跑驗證）**：`slog_ref` 以線性欄進入設計矩陣，所以「目標減 `slog_ref`」與「不減、只加 `slog_ref` 欄」在 α→0 時預測相同；α>0 時差別只是 `slog_ref` 係數往 1 而非往 0 收縮。若主版本同時有殘差與輸入，**效果幾乎全來自原文沒有描述的「reference 當輸入」**，原文有依據的 residual 在此幾乎不起作用。因此定案前並列三個變體，只用驗證 VT 比較：
  - (A) 只殘差、不加 `slog_ref` 欄；
  - (B) 只加 `slog_ref` 欄、目標為 `signed_log(y)`；
  - (C) 兩者皆有（S15 擬定版）。

### 3.3 模型、求解、還原

- **粒度**：每個 `topology_type` 一個模型，沿用 `per_type_runs`（與 M1-02 相同）。
- **求解**：閉式 ridge（`RidgeFit`，一次解出所有 α）。
- **還原**：`ŷ = inverse_signed_log(slog_ref + r̂)`（變體 B 為 `inverse_signed_log(pred)`），沿用 `LOG_CLIP` 並記錄 clipped 筆數。
- 模型有截距（`u_mean`＝訓練殘差均值），不保證 reference VT 處殘差為 0，論文照實寫。

### 3.4 列的取捨

- **reference VT 自身列**：`y_ref = y`、`r ≡ 0`。只出現在訓練集。佔比：stage 1 約 1/2、refit 約 1/3（各 VT 列數 1,494,402，RVT 多 1,372）。預設依 S15 **留在訓練、權重 1**，作為 `vt_ordinal` 的錨點（開關 3）。理由：stage 1 只有 reference＋1 個非 reference VT，丟掉 reference 列則 `vt_ordinal` 零變異被丟棄，模型無法區分驗證 VT。例：E2_SLVT 折、驗證 VT=LVT 時訓練只剩 RVT＋SRAM，丟掉 RVT 後只剩 SRAM（殘差為正），而 LVT 比 RVT 快，預測方向會反。論文須寫明 stage 1 的 `vt_ordinal` 實際只有兩個水準。
- **reference 對應不到的列**：訓練、驗證列若 `y_ref` 為 NaN 一律剔除，筆數寫入 info（四折訓練列預期為 0，可當 assert）。測試列預測為 NaN，不補值。E2_RVT 折因 reference 換成 LVT，有 1,372 列（28 張表）對應不到。

### 3.5 α 選擇與逐 seed refit

1. Stage 1：`resolve_split(index, manifest, seed)` 的 train 列擬合；對 `RIDGE_ALPHAS`（10⁻⁸–10¹，10 個）逐一預測驗證 VT，還原到 ps 後以 `macro_mae(cells_val, |pred − y|)` 選最小者。只用 reference 有對應的驗證列。
2. Stage 2：以 train＋validation（3 個訓練 VT）重建 `RidgeFit`，用選定 α 預測留出 VT。
3. 留出 VT 的 y 只在 `Recorder.record` 評分時讀取。
4. seed 只透過驗證 VT 影響結果，每折只有 2 組不同結果。預設沿用 `per_type_runs` 的 memo，5 個 seed 各寫一列（`reused_from_seed`），可直接套 S1 的「同驗證 VT 內平均、再對兩個驗證 VT 等權」（呈現方式見開關 5）。
5. α 格點不需因目標改成殘差而調整（ridge 解對目標縮放為線性，α 作用在標準化特徵上）。

### 3.6 評分 scope

- 四折**一律不傳 `all`**（仿 `cmd_ratio` 的 `use` 寫法），只傳：`primary`（163 cells × reference 有對應，與 `vt_ratio` 相同）、`common_ratio_sensitivity`、新 scope「167 cells × reference 有對應的列」（EXPERIMENT_PLAN Block 2 第 238 行要求附報）。
- Recorder `required=("primary",)`。
- summarize：`required_scopes()` 為 `ridge_plus` 加分支（上述三個 scope）；`expected_runs` 只登記 `("ridge_plus","E2") = 4 × 5`。
- 結果與 M1-06 `k=1` 照抄 reference、`vt_ratio`、`ridge_log_quad` 並列，分內插（LVT、RVT）與外插（SLVT、SRAM）。

---

## 4. 與 LIBMixer 的差異（論文須明講）

| 面向 | LIBMixer | 本研究 |
|---|---|---|
| VT 軸 | 連續 Φg，41 點、步距 0.005 eV，並同時變 Vdd、T，共 1025 組 | 4 個離散 VT flavor，`vt_ordinal` 編碼；corner 只當特徵 |
| 測試協定 | 排除 45 個 PVT 組合；各軸值域皆在訓練範圍內，但在固定 (V,T) 切片看，Φg 端點距最近訓練格點一步（0.005 eV），屬極短距外推〔詮釋〕 | 留出整個 VT；SLVT／SRAM 為外插，LVT／RVT 為缺整個水準的內插 |
| 訓練量 | 800 組 library | 每折 3 個訓練 VT，其中 1 個是 reference |
| reference 佔比 | 原文未說 reference 是否在 1025 組內或作為訓練目標；若有，至多 1 組〔推測〕 | 佔訓練列 1/3–1/2，殘差恆 0，處理方式須寫明 |
| reference 定義 | 選 1 個 corner 的一份 library（未說哪個） | 同 cell、同 corner 在 reference VT 的表，每個 corner 各一張 |
| log 形式與殘差域 | 未給公式、未說殘差的域 | `signed_log`（有 4,280 列負 delay），殘差在 signed_log 域 |
| 特徵與求解 | 未交代；推測為迭代訓練 | quad 設計、閉式 ridge、驗證 VT 選 α 後 refit；可能加 `slog_ref` 輸入 |
| 粒度與資料類型 | timing、power、leakage，依 data type 訓練 | 只做 delay，每個 topology_type 一個模型 |
| 資料來源 | 自行特性化 198 cells（含 SEQ） | 官方 ASAP7 .lib 組合邏輯 cell，主表 163 cells |
| 指標 | MAE、MAPE、R²，聚合方式未說明 | cell 等權 macro MAE、P99RE、macro R² |
| 比較基準 | Ridge（min-max、無殘差）對 Ridge+ | `ridge_log_quad` 已含 log，Ridge+ 相對它的差只代表 reference 殘差／輸入的效果，不等同 LIBMixer 的消融 |

結論：兩邊的 MAPE、R² 不能並列比較；若不另跑原版 Ridge，論文不能把「8.21%p」當作本研究的預期。

---

## 5. 實作步驟與測試清單

### 5.1 實作步驟

1. 對照 PDF（Fig. 2、§3.2、§4.1.3、式 (1)、Table 5）回答 6.2；使用者決定 6.1。程式可同時開工，但**smoke 與變體比較階段不得輸出任何 test 指標**。
2. `scripts/plan_v4_m1.py` 新增 `ridgeplus_fit_type(cache, names, part, refit, seed, args, y_ref)`：照抄 `ridge_fit_type` 的 quad 分支，改目標、加 `slog_ref` 欄、改還原式、剔除 `y_ref` 為 NaN 的訓練與驗證列；以參數切換變體 A／B／C；方法名 `ridge_plus`；detail 記 `n_ref_rows_train`、`n_dropped_unmatched`、`clipped`。
3. `per_type_runs` 兩個小擴充，預設值保持原行為（M1-02、M1-03 不得受影響）：(a) 可選 per-manifest 勾子，對全部列算一次 `reference_values(cache.index, cache.y, np.arange(len(cache.y)), manifest["reference_vt"])` 傳給 fit_type；(b) 可覆寫 `required` 與 scope 清單。
4. 新增子命令 `ridgeplus`（只接受 E2）與 `cmd_ridgeplus`；scope 依 3.6。
5. info 寫入 `reference_vt`、`validation_vt`、`reference_match_rate`、各 type 的 α 與 `val_macro_MAE`、stage 1／stage 2 列數、變體代號，並註明 Tier 2。
6. summarize：方法清單、`summarize_e2_equal_valvt`、`required_scopes()` 分支、`expected_runs` 只登記 E2（3.6）。第 743 行「M1 GO also needs M1-05」提示於跑完並核對後才移除。
7. 用 `--types` 選 1 個小 type smoke（只看驗證指標），再以驗證 VT 比較變體 A／B／C 與 reference 列處理；使用者鎖定主版本後，才跑全部 4 折並開 test。
8. 論文方法章與 EXPERIMENT_PLAN S15 補上第 4 節差異；名稱建議「LIBMixer 式 Ridge+（本研究改編）」，由使用者定稿。S15「`all` 另報」與 Block 2 第 238 行牴觸，須修正 S15（不在本文件範圍）。

### 5.2 測試清單

**防洩漏**
- [ ] 把留出 VT 所有列的 `cache.y` 換成亂數後重跑一折，預測逐位元相同。
- [ ] 刪掉一半測試列後重跑，剩餘測試列預測不變（抓特徵面 transductive 洩漏）。
- [ ] 隨機抽測試列，用獨立寫法（pandas merge on `POINT_KEY`＋`vt_class == reference_vt`）重算 `y_ref`，與勾子傳入值比對（抓列索引錯位）。
- [ ] assert `reference_vt ≠ heldout_vt`、`≠ validation_vt`；`y_ref` 對照表只由 reference VT 列建立。

**正確性**
- [ ] reference VT 自身列：`y_ref == y`、`r == 0`（精確相等）。
- [ ] 還原往返：以真實 `r` 代入 `inverse_signed_log(slog_ref + r)`，與 y 誤差在浮點容許內；涵蓋負 delay 與接近 0 的值。
- [ ] `r̂` 強制為 0 時，預測在浮點容許內等於 `y_ref`；M1-06 存在後，分數與其 `k=1` 一致。
- [ ] 合成資料：令 `signed_log(y) = signed_log(y_ref) + c·(vt_ordinal − ref_ordinal)`，小 α 下留出 VT 誤差接近 0。
- [ ] α=1e-8 時變體 (B) 與 (C) 的預測差在數值容許內（驗證 3.2 的代數關係）。

**資料與 scope**
- [ ] E2_RVT：1,372 列無對應的測試列預測為 NaN，`primary` 全部有限；其餘三折印出 `reference_match_rate`。
- [ ] `primary` 的 cell 數為 163，列數與同折 `vt_ratio` 的 `primary` 相同。
- [ ] 任何折都沒有寫入 `all` scope；`summary` 不出現 `ridge_plus / all`。
- [ ] refit 訓練列數＝3 個訓練 VT 中 reference 有對應的列數；stage 1、stage 2 列數寫入 info。

**再現性與回歸**
- [ ] 同折、相同驗證 VT 的不同 seed 預測完全相同；重跑兩次逐位元相同。
- [ ] 改動 `per_type_runs` 後，用 1 個 type 重跑 `ridge`，比對 `info.per_type[type]` 的 `alpha`、`val_macro_MAE`、`n_columns` 與 `.npz` 中該 type 測試列預測（逐位元或 `rtol=1e-12`）；不比 scope 指標（`--types` 會縮小評分列）。

**合理性（只記錄、不當門檻）**
- [ ] 驗證 VT 上 Ridge+ 的 macro MAE 是否不高於 `k=1`；若更差，先查 reference 列處理與 `vt_ordinal`，不得看 test 調整。

---

## 6. 待確認事項

### 6.1 須使用者決定（主版本須在看 test 前鎖定）

1. **殘差域**：signed_log 域（S15 擬定）或線性域。
2. **是否加 reference 輸入／變體選擇**：(A) 只殘差、(B) 只輸入、(C) 兩者皆有。依 3.2 的代數關係，(C) 的效果幾乎來自原文未描述的輸入；選 (C) 時論文能否仍稱「LIBMixer 式」需斟酌。
3. **reference VT 自身列**：留著當錨點（S15 擬定）、丟棄、主版本加敏感度版本，或改採 S12／S13 的 paired-VT 設計（任兩個訓練 VT 互為 source→target，推論時 source 固定為 reference；無恆 0 殘差列）；或明寫因專班範圍不做 paired-VT。「降權」需要改 `RidgeFit`（加權均值、標準差、QR），不是單純開關。
4. **多項式特徵**：沿用 `ridge_log_quad` 的 quad 設計，或花時間讀 Klemme [6] 對齊其特徵。
5. **seed 呈現**：專班範圍第 19 行寫「CPU 確定性不需 seed」，S7 寫逐 seed。每折 2 個結果（兩個驗證 VT）無法省略，問題在於寫 5 列或 2 列，以及 SD 的意義（依 S2 為驗證 VT 間差異）。
6. **模型粒度**：每個 topology_type 一個模型是否接受。
7. **是否另跑 LIBMixer 原版 Ridge**（線性 min-max、無殘差）以重現 Ridge 對 Ridge+ 消融；不跑則不能引用 8.21%p 作為預期。
8. **是否啟動備援**（第 8 節）。
9. ~~修正 S15「`all` 另報」~~（已於 2026-12-19 修正為 `matched_all`、不寫 `all`）。

### 6.2 須對照 PDF

1. ~~Fig. 2 的連線~~（已由使用者核對：reference 在 prediction 前加回，殘差分支有 2D batch norm，PVT＋reference 同為輸入）。仍未知：Ridge+ 是否也以 reference 為輸入。預設採變體 C（最貼近 LIBMixer 本體），A／B 作驗證 VT 比較；殘差域維持 signed_log 並標為詮釋。
2. 式 (1) 的完整符號（各抽取版本辨識程度不一）。
3. §3.2／§3.2.1 是否有任何字句交代殘差或 log 的域。
4. Table 3、4、5 數值（全部來自文字抽取後逐欄對位）；Table 5 粗體位置。
5. 內文與 Table 5 的兩處不一致：「2.23×」只對得上 Train MSE 列的比值平均，而內文寫 test；「1.08%p」在表中找不到（Ridge+ 減 Ours 為 0.50／1.28／0.13／0.76）。若論文要引用，須人工確認。
6. reference corner 是否有任何說明（目前只有 Fig. 1 `Select 1 Corner`）。
7. 參考文獻 [6] 的完整標題與其 Ridge 特徵、是否含 classification 修正（若 6.1 第 4 點決定要讀）。

---

## 7. 審查者發現的問題與採納情形

審查結論：needs-fixes；規劃本身無資料洩漏，兩段式 α 選擇與現有程式一致。以下 8 點均已採納，修正內容反映在第 3、4、5 節。

| # | 問題 | 採納後的處理 | 反映位置 |
|---|---|---|---|
| 1 | summarize 漏改 `required_scopes()`（E2 非 ratio 方法要求 `all`，E2_RVT 必 FAIL）；`expected_runs` 的 tuple 同時登記 E1／E3 | 為 `ridge_plus` 加 scope 分支；`expected_runs` 只登記 E2 4×5 | 3.6、5.1-6 |
| 2 | 只改 `required` 不夠：其餘三折會寫入 `all`，summary 靜默輸出只含 1 折的 `all / interpolation` | 四折都不傳 `all`；加對應測試 | 3.6、5.2 |
| 3 | 「LIBMixer reference 只佔 1/1025」把推論寫成事實 | 改為「原文未說明；若有，至多 1 組」並標推測 | 4 |
| 4 | 未指出殘差與 `slog_ref` 輸入在 α→0 時等價，效果幾乎全來自原文未描述的輸入 | 寫入代數關係；並列變體 A／B／C 只用驗證 VT 比較；加 B=C 測試 | 3.2、5.2、6.1-2 |
| 5 | 回歸測試以 `--types` 跑 1 個 type 與全量 jsonl 比 scope 指標，比不起來 | 改比 `info.per_type` 與 `.npz` 預測 | 5.2 |
| 6 | 防洩漏測試只抓 y 洩漏，抓不到特徵面 transductive 洩漏與 `y_ref` 列索引錯位；「等於 `y_ref`」不保證逐位元 | 加刪半測試列、獨立重算 `y_ref` 兩個測試；改為浮點容許並註明依賴 M1-06 | 5.2 |
| 7 | 「稠密格點內插」說得過頭，原文自稱 extreme corners，角點在 Φg 軸是一步外推 | 改為「各軸值域在訓練範圍內，但 Φg 端點為一步（0.005 eV）極短距外推」；不可並列比較的結論不變 | 4 |
| 8 | 「降權」在 `RidgeFit` 做不到；漏列 S12／S13 的 paired-VT 設計 | 降權註明需改 `RidgeFit`；paired-VT 列入選項 | 6.1-3 |

另採納審查者的兩項風險提醒：主版本三個開關須在看 test 前鎖定，smoke 階段不得輸出 test 指標（5.1-1、5.1-7）。

精讀摘要之間的不一致：部分摘要稱 LIBMixer 測試為「稠密格點內插」、reference 佔「1/1025」，本文件依審查意見改寫如上；Table 4 的 mixer block 數與 hidden channel 有一份摘要認為對位不確定，該表與 Ridge+ 無直接關係，列入 6.2-4。

---

## 8. 備援方案與工時估計

### 8.1 備援

- **完整備援**（EXPERIMENT_PLAN 專班範圍第 19 行）：若對照 PDF 後無法合理對應或過於複雜，Tier 2 只放 M1-06 `k=1` 照抄 reference 與 Tier 1 的 `ridge_log_quad`，論文將 LIBMixer 式 Ridge+ 列為未來工作。
- **較輕退路**（需使用者同意）：若只是 6.2 第 1–3 點無法從 PDF 判定，照 S15 擬定版或使用者選定的變體實作，論文明講這幾點是本研究的詮釋。
- 是否啟動任一備援由使用者決定。

### 8.2 工時（規劃者估計，未量測 M1-02 實際運算時間）

| 項目 | 估計 |
|---|---|
| 對照 PDF、確認待決事項 | 0.5–1 天 |
| 實作（約 80–120 行＋`per_type_runs` 小改）與測試 | 2–3 天 |
| 全量 4 折＋彙整（運算量與 M1-02 ridge 同級，純 CPU） | 0.5–1 天 |
| 審查後新增（變體 A／B／C 驗證比較、額外 3 個測試、summarize 分支） | 約 0.5–1 天（撰寫者估計） |
| **合計** | 約 3.5–6 個工作天，大致落在計畫預估的 1–1.5 週內 |
