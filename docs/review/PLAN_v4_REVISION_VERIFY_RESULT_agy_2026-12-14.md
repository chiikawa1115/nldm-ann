# agy 驗證結果與建議：PLAN v4 修訂計畫與 E2 重訓程式驗收（2026-12-14）

- **受審文件**：`docs/PLAN_v4_REVISION_2026-12-11.md`（含 2026-12-12 §G sky130 遷移評估、2026-12-13 §H 指導教授範圍定案）及 `e1724c6` 訓練器更新（`src/plan_v4_train.py`、`tests/test_plan_v4_train.py`、`docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` S8 補充）
- **驗證清單**：`docs/review/AGY_VERIFY_PLAN_v4_REVISION_2026-12-11.md`（全 79 條逐條核對，未合併任何項目）
- **受審分支 / Commit**：`plan-v4` @ `e1724c6`（計畫正文基準 `cae96c2`）
- **驗證環境**：桌機 `DESKTOP-0P2BF8K`（`F:\ana\envs\nldm-v4\python.exe`，GTX 1070 8GB，含本機全量 `data/processed/asap7_nldm.parquet`、`ORFS` 原始 `.lib.gz`、`F:\nldm-ann-work\data\cache\plan_v4` 特徵快取與 M1 `.npz` 預測檔，並實際查詢外部官方網頁與原始檔）
- **不動既有檔原則**：本次未修改任何程式碼、manifests、既有文件或 6 個凍結檔（`tests/test_cached_pipeline.py::test_frozen_sources_and_baseline_untouched` 實測 PASS）；僅依使用者指示新增本審查報告檔並推至 `origin/plan-v4`。

---

## 一、資料與跨溫度（對應計畫 §A，`V-A1`–`V-A16`）

### [V-A1] PASS
- **證據**：實測解析 `data/asap7_sources.json` 的 `files` 陣列，共 `60` 筆；依 `(vt_class, corner)` 交叉計數：`{LVT, RVT, SLVT, SRAM} × {FF, SS, TT}` 全部 12 格每格恰好 `5` 筆（對應 `AO, INVBUF, OA, SEQ, SIMPLE` 5 個 family），`corner` 僅有 `FF`、`TT`、`SS`。
- **說明**：與主張完全相符。

### [V-A2] PASS
- **證據**：
  1. 實測檢查桌機 `C:\Users\User\claude_project\ORFS\flow\platforms\asap7\lib\NLDM\` 內所有 4 個 VT 抽查檔第 56–58 行：
     - `asap7sc7p5t_INVBUF_RVT_{FF,TT,SS}_nldm_220122.lib.gz`：`nom_process : 1;`、`nom_temperature : 0 / 25 / 100;`、`nom_voltage : 0.77 / 0.7 / 0.63;`
     - `asap7sc7p5t_SIMPLE_LVT_{FF,TT,SS}_nldm_211120.lib.gz`、`asap7sc7p5t_AO_SLVT_{FF,TT,SS}_nldm_211120.lib.gz`、`asap7sc7p5t_OA_SRAM_{FF,TT,SS}_nldm_211120.lib.gz` 第 56–58 行數值完全一致。
  2. 桌機實測對全量 `data/processed/asap7_nldm.parquet` 取 `distinct (lib_file, vt_class, corner, nom_voltage_v, nom_temperature_c, nom_process)` 共 `60` 組（每個 `(vt, corner)` 恰 5 份），全部相符無例外。
- **說明**：與主張完全相符。

### [V-A3] PASS
- **證據**：桌機實測對 `data/processed/asap7_nldm.parquet` 的 `(corner, nom_voltage_v, nom_temperature_c, nom_process)` 取去重組合，恰好只有 3 組：`FF (0.77 V, 0.0 °C, 1.0)`、`TT (0.70 V, 25.0 °C, 1.0)`、`SS (0.63 V, 100.0 °C, 1.0)`。
- **說明**：在這 60 份 lib 中，不存在固定 `(P, V)` 而僅變動溫度的任何兩份檔案，溫度、電壓與製程角點完全一對一綁定混雜（confounded）。（細部提醒：連續數值上 $V$ 為等差 `0.77/0.70/0.63` 而 $T$ 為非等差 `0/25/100`，但僅 3 個離散角點使三者完全不可辨識，結論完全成立。）

### [V-A4] PASS
- **證據**：`src/plan_v4_features.py:26` 定義 `PVT_COLUMNS = ["process_code", "nom_voltage_v", "nom_temperature_c"]`，`column_groups`（第 66–81 行）將其排除於 `base_other` 之外並單獨歸入 `"pvt"` 群組（`experiments/plan_v4/feature_cache_reference.json:146-150` 已核對）；`src/plan_v4_train.py::select_columns`（第 89–112 行）不選 `"pvt"` 且以 `assert not (col_set & pvt_group)` 強制攔截。
- **說明**：與主張完全相符。

### [V-A5] PASS
- **證據**：實際抓取 `https://foss-eda-tools.googlesource.com/skywater-pdk/libs/sky130_fd_sc_hd/+/refs/heads/main/timing?format=JSON`，共列出 17 個項目：`sky130_fd_sc_hd__common.lib.json` 加 16 個 corner 檔（`ff_100C_1v65`、`ff_100C_1v95`、`ff_n40C_1v56`、`ff_n40C_1v65`、`ff_n40C_1v76`、`ff_n40C_1v95_ccsnoise`、`ss_100C_1v40`、`ss_100C_1v60`、`ss_n40C_1v28`、`ss_n40C_1v35`、`ss_n40C_1v40`、`ss_n40C_1v44`、`ss_n40C_1v60_ccsnoise`、`ss_n40C_1v76`、`tt_025C_1v80`、`tt_100C_1v80`）。
- **說明**：16 個 corner 名稱與計畫 §A-2 逐一完全相符。

### [V-A6] FAIL
- **證據**：
  1. 檔名層級：`skywater-pdk` 的 `timing/` 與 `cells/inv/` 目錄中確實只有 `*_ccsnoise` 後綴檔，沒有獨立的 `ff_n40C_1v95.lib` / `ss_n40C_1v60.lib`；`OpenROAD-flow-scripts`（`https://api.github.com/repos/The-OpenROAD-Project/OpenROAD-flow-scripts/contents/flow/platforms/sky130hd/lib`）也僅附 `sky130_dummy_io.lib` 與 `sky130_fd_sc_hd__tt_025C_1v80.lib`；`open_pdks` / `volare` 的 `sky130A/libs.ref/sky130_fd_sc_hd/lib/` 會產出 14 份 `*.lib` 與 2 份 `*_ccsnoise.lib`。
  2. **內容層級（實際打開原始 JSON 檔案核對）**：抓取 `https://foss-eda-tools.googlesource.com/skywater-pdk/libs/sky130_fd_sc_hd/+/refs/heads/main/cells/inv/sky130_fd_sc_hd__inv_1__ff_n40C_1v95_ccsnoise.lib.json?format=TEXT` 與 `...__ss_n40C_1v60_ccsnoise.lib.json?format=TEXT`，兩者 `pin,Y -> timing` 內皆明確包含 `['ccsn_first_stage', 'cell_fall,del_1_7_7', 'cell_rise,del_1_7_7', 'fall_transition,del_1_7_7', 'rise_transition,del_1_7_7']`！
- **說明**：這是一個「好消息型 FAIL」。`*_ccsnoise.lib` 是包含 NLDM + CCS noise 的**超集** Liberty 檔，並非「沒有可用的 NLDM 表」。`src/data_loader.py::iter_cell_samples` 只讀取 `cell_rise`/`cell_fall`/`rise_transition`/`fall_transition` 並自然忽略 `ccsn_*`，因此這兩個 corner **有可用 NLDM 資料**（路徑即 `open_pdks`/`volare` 產出的 `sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__{ff_n40C_1v95,ss_n40C_1v60}_ccsnoise.lib`；因含 CCS 波形檔體積較大，建議解析前用預處理腳本剔除 `ccsn_*`/`output_current_*` 區段以省記憶體）。建議修正計畫 §A-2、§A-5、§G-1，註明全部 16 個 corner（含 5 組同 `(P, V)` 溫度對照）皆可抽出 NLDM 表。

### [V-A7] PASS
- **證據**：依 V-A5 完整 16 個 corner 按 `(P, V)` 配對：
  - `tt`: `1.80 V -> {25°C, 100°C}`（2 個）
  - `ff`: `1.56 V -> {-40°C}`、`1.65 V -> {-40°C, 100°C}`（2 個）、`1.76 V -> {-40°C}`、`1.95 V -> {-40°C(ccsnoise), 100°C}`（2 個）
  - `ss`: `1.28 V -> {-40°C}`、`1.35 V -> {-40°C}`、`1.40 V -> {-40°C, 100°C}`（2 個）、`1.44 V -> {-40°C}`、`1.60 V -> {-40°C(ccsnoise), 100°C}`（2 個）、`1.76 V -> {-40°C}`
- **說明**：無任何 `(P, V)` 具備 3 個以上溫度；同 `(P, V)` 具 2 個溫度者恰為 `tt/1.80`、`ss/1.40`、`ff/1.65`（加上依 V-A6 可用的 `ss/1.60`、`ff/1.95` 共 5 組）。

### [V-A8] PASS
- **證據**：由 V-A5 全部 16 個檔名核對，`025C` 僅出現於 `sky130_fd_sc_hd__tt_025C_1v80.lib.json`，其餘 15 個皆為 `n40C`（10 個）或 `100C`（5 個）。
- **說明**：完全相符。

### [V-A9] PASS
- **證據**：
  1. 實際查詢 `https://github.com/The-OpenROAD-Project/asap7`（`.gitmodules` 指向子模組 `The-OpenROAD-Project/asap7_pdk_r1p7`）下 `models/hspice/` 目錄，包含 `7nm_FF_160803.pm`（41,657 B）、`7nm_SS_160803.pm`（41,631 B）、`7nm_TT_160803.pm`（41,629 B）及短名 symlink，採 HSPICE 專屬 BSIM-CMG `level = 72` 語法。
  2. 證據等級：**官方文件級**（ASAP7 官方僅附 `models/hspice/*.pm`；ngspice 官方手冊對 BSIM-CMG 採 OSDI/OpenVAF 載入 `bsimcmg.osdi`，不原生直接支援未修改的 HSPICE `level = 72` `.pm` 檔）輔以**使用者社群回報**（ngspice 論壇與 GitHub 移植案例皆須改寫 model header／語法與 OSDI 綁定）。
- **說明**：完全相符。

### [V-A10] PASS
- **證據**：實際檢索 `stineje/CharLib`、`xcell`（WOSET 2022 論文）、`lctime`、`libretto` 等開源 characterizer 之 GitHub repo、issues 與公開文獻，實例均集中於 OSU350、FreePDK45、ROHM180 或 sky130，未發現任何在 ASAP7（7nm FinFET BSIM-CMG）上成功產出 `.lib` 的公開紀錄。
- **說明**：主張成立。

### [V-A11] 待確認
- **證據**：
  1. 本桌機無 `docs/literature/pdf/2016_Clark_ASAP7.pdf`（該資料夾被 `.gitignore` 排除，僅存筆電）。
  2. 直接讀取官方 `https://raw.githubusercontent.com/The-OpenROAD-Project/asap7_pdk_r1p7/master/models/hspice/7nm_TT_160803.pm`（543 行），確認模型卡內明確含有：
     - 第 42 行：`tnom = 25`
     - 第 89–92 行：非零溫度相依參數 `tbgasub = 0.000473`、`tbgbsub = 636`、`ute = -0.7`、`ua1 = 0.001032`、`ucste = -0.004775`、`at = 0.001`、`ptwgt = 0.004`、`tgidl = -0.007`、`igt = 2.5`；
     - **但同處第 89、92 行明確設為零**：`kt1 = 0`、`kt1l = 0`、`prt = 0`。
- **說明**：模型在 HSPICE 更改 `.TEMP` 時雖會透過能隙與遷移率溫度參數產生 delay 變化，但臨界電壓顯式溫度係數 `kt1 = 0` 與串聯電阻溫度係數 `prt = 0` 屬未經矽量測校準之 predictive 預設值，能否在 7nm 低壓 FinFET 正確呈現溫度相依性（含 Temperature Inversion）且與官方 lib 吻合，仍缺實際 HSPICE 模擬驗證與 `2016_Clark_ASAP7.pdf` 原文核對。（依 §H 老師已取消跨溫度必做，此不確定性已不影響主線。）

### [V-A12] PASS
- **證據**：實際查詢 `https://foss-eda-tools.googlesource.com/globalfoundries-pdk/libs/gf180mcu_fd_sc_mcu7t5v0/+/refs/heads/main/liberty?format=JSON`，完整 15 份檔案清單為：
  - `gf180mcu_fd_sc_mcu7t5v0__ff_125C_1v98.lib`、`gf180mcu_fd_sc_mcu7t5v0__ff_125C_3v60.lib`、`gf180mcu_fd_sc_mcu7t5v0__ff_125C_5v50.lib`
  - `gf180mcu_fd_sc_mcu7t5v0__ff_n40C_1v98.lib`、`gf180mcu_fd_sc_mcu7t5v0__ff_n40C_3v60.lib`、`gf180mcu_fd_sc_mcu7t5v0__ff_n40C_5v50.lib`
  - `gf180mcu_fd_sc_mcu7t5v0__ss_125C_1v62.lib`、`gf180mcu_fd_sc_mcu7t5v0__ss_125C_3v00.lib`、`gf180mcu_fd_sc_mcu7t5v0__ss_125C_4v50.lib`
  - `gf180mcu_fd_sc_mcu7t5v0__ss_n40C_1v62.lib`、`gf180mcu_fd_sc_mcu7t5v0__ss_n40C_3v00.lib`、`gf180mcu_fd_sc_mcu7t5v0__ss_n40C_4v50.lib`
  - `gf180mcu_fd_sc_mcu7t5v0__tt_025C_1v80.lib`、`gf180mcu_fd_sc_mcu7t5v0__tt_025C_3v30.lib`、`gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib`
- **說明**：三個電壓域上毫無例外皆為「ff／ss 各有 −40 °C 與 125 °C、tt 只有 25 °C」，完全相符。

### [V-A13] PASS
- **證據**：由 V-A7 與 V-A8，sky130 每個固定 `(P, V)` 最多僅 2 個溫度點，且 `25 °C` 僅出現在 `tt/1.80 V`。
- **說明**：留出任一 corner 時，同 `(P, V)` 至多剩 1 個溫度點，無法做固定 `(P, V)` 的單軸溫度內插；僅能主張「未見 `(P, V, T)` 組合」與「固定 `(P, V)` 下由一個溫度推另一個（溫度遷移／外推）」。計畫 §A-3、§A-5 邊界嚴謹無反例。

### [V-A14] PASS
- **證據**：由 V-A3，ASAP7 60 份 lib 僅有 3 組 `(P, V, T)` 組合且與 corner 一對一綁定。
- **說明**：無法辨識溫度單獨效應，故只用 ASAP7 三個 corner 不能支持任何「跨溫度」主張，邏輯完全成立。

### [V-A15] PASS
- **證據**：計畫 §A-4 第 1 點及 §H（2026-12-13 指導教授回覆）。
- **說明**：在 ASAP7 現有資料上，溫度變動僅存在於 corner 之間，故回饋第 2 點與第 3 點確實互斥，開工前先向老師確認完全正確（且 §H 證明此詢問已成功為論文鎖定最聚焦的範圍）。

### [V-A16] PASS
- **證據**：`src/data_loader.py:23-26` 註明產生 `data/processed/sky130hd_tt.parquet` 的 CLI 指令（`python src/data_loader.py --lib data/external/sky130hd/sky130_fd_sc_hd__tt_025C_1v80.lib --out data/processed/sky130hd_tt.parquet`），第 52–82 行已內建 `_CORNER_RE` 與 `ns->ps` / `pF->fF` 自動單位換算；`data/sources.json` 僅列 nangate45，sky130 係由 `src/data_loader.py` 直接抽取。
- **說明**：現有 parser 確實可解析 sky130 `.lib`；但就 v4 特徵移植工作量而言，結合下方 `V-G-S3`、`V-G-S4` 查出多處寫死 ASAP7 與凍結檔限制，§A-3 初估「4–6 天」偏樂觀，計畫後來在 §G-4 調整為「寫程式 1–1.5 週、含審查與桌機實跑總計約 2 週」才屬合理。

---

## 二、跨 VT（對應計畫 §B，`V-B1`–`V-B16`）

### [V-B1] PASS
- **證據**：
  1. `src/plan_v4_splits.py:68-69`：`E2` 在 `vt == "RVT"` 時設定 `pin_cap_feature = "pin_cap_ref_vt_lvt"`，其餘三折為 `"pin_cap_ref_vt"`。
  2. 桌機核對 `experiments/plan_v4/manifests/E2_{SLVT,LVT,RVT,SRAM}.json`：`E2_RVT.json` 為 `pin_cap_ref_vt_lvt`，其餘三份皆為 `pin_cap_ref_vt`。
  3. `src/plan_v4_train.py::select_columns`（第 97–120 行）在 E2 僅選 `manifest["pin_cap_feature"]`，並以 `assert "pin_cap_own" not in col_set` 與 `assert "related_pin_cap_missing" not in col_set` 擋下。
- **說明**：完全相符，零 pin cap 洩漏。

### [V-B2] PASS
- **證據**：`scripts/plan_v4_m1.py:311, 318` 直接匯入 `from plan_v4_train import select_columns` 並以 `names = select_columns(cache.meta["groups"], manifest)` 選欄。
- **說明**：M1 的 Ridge 與 LightGBM 與 MLP 使用完全相同的欄位選擇邏輯。

### [V-B3] PASS
- **證據**：逐欄核對 `experiments/plan_v4/feature_cache_reference.json:100-133` 的 32 個 `base_other` 欄位（及 `src/features.py:86-121`、`src/plan_v4_features.py:52-80`）：`log_slew`、`log_load`、`drive_strength`、`drive_strength_missing`、`n_input_pins`、`n_output_pins`、`function_{input,not,and,or,xor}_count`、`logic_*`（17 欄）、`table_*`（4 欄）。原始 `related_pin_cap_ff` 已於 `src/plan_v4_features.py:53` 移除；`vt_*` 與 `pvt` 皆已隔離於獨立群組。
- **說明**：未發現任何直接或間接洩漏留出 VT 身分或 delay 之欄位。（註：`table_{rise,fall}_transition`、`logic_{DFF,LATCH}`、`drive_strength_missing` 在主線為常數 0，標準化時自動以 `std=1.0` 處理，無害。）

### [V-B4] PASS
- **證據**：`src/plan_v4_features.py:29-45`：`key = ["cell_base", "related_pin"]`，呼叫 `ref("vt_class", "RVT", "pin_cap_ref_vt")` 時 `other = ["corner"]`，從 `caps[caps["vt_class"] == "RVT"]` 以 `on=["cell_base", "related_pin", "corner"]`、`validate="many_to_one"` 合併回全表，並在任一缺值時 `raise ValueError`。
- **說明**：完全相符。

### [V-B5] PASS
- **證據**：`src/plan_v4_splits.py:171-176`：`train_vts = [v for v in VT_ORDER if v not in (manifest["heldout_vt"], manifest["reference_vt"])]`，依 `SEEDS.index(seed) % len(train_vts)` 輪替。4 折 × 5 seeds（`11, 23, 37, 53, 71`）完整列舉：
  - `E2_SLVT`（heldout=`SLVT`, ref=`RVT`）：`11->LVT`, `23->SRAM`, `37->LVT`, `53->SRAM`, `71->LVT`
  - `E2_LVT`（heldout=`LVT`, ref=`RVT`）：`11->SLVT`, `23->SRAM`, `37->SLVT`, `53->SRAM`, `71->SLVT`
  - `E2_RVT`（heldout=`RVT`, ref=`LVT`）：`11->SLVT`, `23->SRAM`, `37->SLVT`, `53->SRAM`, `71->SLVT`
  - `E2_SRAM`（heldout=`SRAM`, ref=`RVT`）：`11->SLVT`, `23->LVT`, `37->SLVT`, `53->LVT`, `71->SLVT`
- **說明**：全部 20 組驗證 VT 皆非留出 VT，亦非參考 VT。

### [V-B6] PASS
- **證據**：`scripts/plan_v4_m1.py:339` 傳入 `refit=(exp == "E2")`；`ridge_fit_type` 第 382–384 行與 `lgbm_fit_type` 第 425–430 行均在 `if refit:` 分支以 `train + validation` 合併重訓；`docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md:41` 明確記載；且 `experiments/plan_v4/m1/{ridge_log_quad,lgbm}/E2.jsonl` 紀錄中 `refit_train_plus_validation` 均為 `true`。
- **說明**：完全相符。

### [V-B7] PASS
- **證據**：在計畫受審基準 commit `cae96c2` 的 `src/plan_v4_train.py:316-456` 中，`run_training` 僅以 `train_idx`（2 個 VT）擬合標準化與訓練模型、`val_idx` 僅作早停，沒有把 `val_idx` 併回重訓的程式路徑。
- **說明**：主張對基準版本 `cae96c2` 完全成立；此缺口已於 2026-12-13 commit `e1724c6` 補齊（見下方 `V-T1`–`V-T10`）。

### [V-B8] PASS
- **證據**：以 `E2_LVT`（`vt_ordinal=1`）、seed 11（驗證 VT 為 `SLVT`，`vt_ordinal=0`）推演：未重訓時訓練集僅餘 `{RVT(2), SRAM(3)}`，預測 `LVT(1)` 實為低 VT 側外插；已重訓的 M1 基準則以 `{SLVT(0), RVT(2), SRAM(3)}` 包夾 `LVT(1)`（真內插）。
- **說明**：推演與計畫 §B-2 完全一致。

### [V-B9] PASS
- **證據**：計畫 §B-2 建議（取各驗證折最佳 epoch 中位數再用 3 VT 重訓）與 `EXPERIMENT_PLAN.md:115` / `e1724c6` 實際實作（逐 seed 取該 seed 驗證 VT 的 `best_epoch` 用 3 VT 重訓）皆僅使用訓練集內 VT，完全不接觸 test。
- **說明**：防洩漏邏輯成立。附兩點提醒：(1) 計畫 §B-2 文字寫「各驗證折最佳 epoch 的中位數」，但 `e1724c6` 已依 `EXPERIMENT_PLAN.md` 鎖定規範實作為「逐 seed 各自 `best_epoch`」（與 M1 LightGBM 對齊），建議同步修正 §B-2 文字以免前後不一致；(2) 固定 `micro_batch` 下 3-VT 樣本數為 2-VT 的 1.5 倍，對大 type 跑相同 `best_epoch` 會使 AdamW 更新步數增加 ~50%，若未來加 Cosine LR 排程需注意兩段 `T_max` 對齊。

### [V-B10] PASS
- **證據**：核對 `experiments/plan_v4/m1/summary.md`（scope `primary`，內插 / 外插 `macro_MAE`）：
  - `vt_ratio`：`3.4725` / `5.8365` → `3.47 / 5.84`（第 55–56 行）
  - `ridge_log_quad`：`8.4929` / `13.6442` → `8.49 / 13.64`（第 43–44 行）
  - `ridge_log_linear`：`15.2139` / `19.3107` → `15.21 / 19.31`（第 31–32 行）
  - `lgbm`：`19.2347` / `21.0183` → `19.23 / 21.02`（第 15–16 行）
- **說明**：四捨五入至小數點後兩位完全相符。

### [V-B11] PASS
- **證據**：
  1. `experiments/plan_v4/m1/lgbm/E2.jsonl`（`primary` scope）：
     - `E2_LVT`：`s11` `MAE = 19.2322 ps, MAPE = 29.4362%`；`s23` `MAE = 19.2404 ps, MAPE = 29.4600%`
     - `E2_RVT`：`s11` `MAE = 19.2359 ps, MAPE = 21.5759%`；`s23` `MAE = 19.2310 ps, MAPE = 21.5702%`
  2. **桌機直接比對 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\lgbm/E2_{LVT,RVT}_s{11,23}.npz` 與相鄰訓練 VT 同格點真值（共 1,494,402 個可配對格點）**：
     - `E2_LVT_s11` 預測 vs **實際 RVT**：`MAE = 0.3597 ps`、中位數差距 `0.2054 ps`、**78.5% 差距 < 0.5 ps、98.6% 差距 < 2 ps**（vs 實際 SLVT 差距達 `32.8326 ps`）；`E2_LVT_s23` vs 實際 RVT：`MAE = 0.4838 ps`、**97.6% < 2 ps**。
     - `E2_RVT_s11` 預測 vs **實際 LVT**：`MAE = 0.2753 ps`、中位數差距 `0.1561 ps`、**85.2% 差距 < 0.5 ps、99.2% 差距 < 2 ps**（vs SLVT `11.9582 ps`、vs SRAM `51.0375 ps`）；`E2_RVT_s23` vs 實際 LVT：`MAE = 0.4944 ps`、**98.0% < 2 ps**。
- **說明**：主張獲得決定性實證！樹模型切分 `vt_ordinal` 加上 `E2_LVT`/`E2_RVT` 分別使用 RVT/LVT 的參考 pin cap，使 LightGBM 在 `E2_LVT` 近乎逐點照抄 RVT 表、在 `E2_RVT` 近乎逐點照抄 LVT 表，故兩折絕對誤差皆等於 $|y_{\text{RVT}} - y_{\text{LVT}}| \approx 19.23\text{ ps}$，而分母 $y_{\text{LVT}} < y_{\text{RVT}}$ 造成 MAPE 不同。

### [V-B12] PASS
- **證據**：`experiments/plan_v4/m1/summary.md:4` 明確說明；`scripts/plan_v4_m1.py:326-329` 以 `share = (name, validation_vt(manifest, seed))` 快取重用結果，搭配確定性 Ridge 與 `deterministic=True` + `bin_construct_sample_cnt=2_000_000` 的 LightGBM，seeds `11/37/71` 與 `23/53` 各共享同一計算。
- **說明**：每折確為 2 個有效獨立結果而非 5 個。

### [V-B13] PASS
- **證據**：核對計畫 §B-3 Tier 1/2/3 分級表與 `scripts/plan_v4_m1.py:155, 478-484, 640-642`：`vt_ratio` 所用 4 顆校準 cell 在 `primary` scope 已被排除且 `.npz` 對應列被設為 `np.nan`，無任何方法被誤歸入不同資訊量之 Tier。
- **說明**：完全相符。（但注意 §H-3 第一條判準寫法容易把 Tier 2 `M2-REF` 直接與 Tier 3 `vt_ratio` 比較，見文末「最危險的 3 個假設」第 1 點。）

### [V-B14] PASS
- **證據**：`src/plan_v4_baselines.py:269-283` 的 `reference_values` 僅查 `index["vt_class"] == reference_vt` 之 delay，設 $k=1$ 即直接輸出 `y_ref`，不使用任何留出 VT 資料。
- **說明**：邏輯完全成立，且由 `V-B11` 可知在內插折連 LightGBM（19.23 ps）都幾乎無法優於此 `k=1` 下限，放在 Tier 2 主表非常有說服力。

### [V-B15] 待確認
- **證據**：
  1. 核對 `PLAN_v4_REVISION_2026-12-11.md` §B-4 與 §F-4：僅並列選項 (i)–(iv) 之優缺點，並於 §F-4 明寫「不建議，由你讀完文獻決定」，沒有替使用者選定。
  2. 核對 `docs/literature/READING_PLAN_2026-12-05.md:10, 13, 14, 26`：選項 (i) 高次 PRR（Klemme 2020）、(ii) PRR+PRED（Tang 2025）、(iii) LIBMixer §4.1.3 reference residual 之摘要與閱讀計畫一致。
  3. 唯 `docs/literature/pdf/` 受 `.gitignore` 排除、桌機上無該 3 篇論文 PDF 原檔。
- **說明**：因桌機缺少 PDF 原文無法逐字核對 LIBMixer §4.1.3、Tang 2025、Klemme 2020 的精確公式與定義，故標為「待確認」（待使用者於筆電翻閱 PDF 原文確認即可）。

### [V-B16] PASS
- **證據**：`experiments/plan_v4/m1/<method>/E2_per_cell.csv` 與 `F:\nldm-ann-work\data\cache\plan_v4\m1_preds\m1\<method>\per_cell\*.csv` 皆已保存每個 `run_id`、`scope`、`cell_base` 的逐 cell 指標。
- **說明**：同意。E2 每折固定 163 顆 `cell_base`，且基準有效 seed 數 $n=2$（`vt_ratio` 甚至 $n=1$），seed 標準差無法量化跨 cell 泛化不確定性；改採「每顆 cell 先取各 seed 平均，再對 163 顆 cell 做 paired bootstrap（10,000 次）」最合適。提醒：目前 `src/plan_v4_train.py` 尚未輸出 `per_cell.csv`，M2 聚合腳本須補寫此檔才能與 M1 配對檢定。

---

## 三、對照組與 R²（對應計畫 §C，`V-C1`–`V-C8`）

### [V-C1] PASS
- **證據**：`experiments/plan_v4/m1/summary.md`（E1, scope `all`）：`lgbm = 1.2116`（第 9 行）、`lut_linear = 1.9758`（第 21 行）、`ridge_log_quad = 9.6561`（第 37 行）、`lut_linear_logaxes = 10.0147`（第 23 行）、`ridge_log_linear = 16.8005`（第 25 行）。
- **說明**：四捨五入至小數點後兩位完全相符。

### [V-C2] PASS
- **證據**：`experiments/plan_v4/m1/summary.md`：E1 (`all`) 中 `ridge_log_quad` `9.6561 < 16.8005`、`lut_linear` `1.9758 < 10.0147`；E2 (`primary`) 中 `ridge_log_quad` `8.4929 / 13.6442 < 15.2139 / 19.3107`；E3 外插中 `ridge_log_linear` `27.5913 < ridge_log_quad 29.5451`。
- **說明**：移到附錄不會漏掉主表（E1/E2）任何最佳結果。微小修正建議：計畫 §C-2 第 290 行寫「分別被 `ridge_log_quad`、`lut_linear` 全面壓過」，建議加註「在主線 E1／E2 上全面壓過（E3 外插 `ridge_log_linear` 略優於 `ridge_log_quad`，於 E3 附錄討論）」，措辭更嚴謹。

### [V-C3] PASS
- **證據**：計畫 §C-1 保留 `lut_linear`（業界表內插值）、`ridge_log_quad`（線性回歸代表）、`lgbm`（最強 tabular 樹模型）、`vt_ratio`（有 reference 業界比例縮放）。
- **說明**：已完整涵蓋口試委員必問的四大對照家族（再輔以免費的 `k=1` 照抄參考表下限，非常齊全）。

### [V-C4] PASS
- **證據**：桌機由 `experiments/plan_v4/m1/{size_ratio,lgbm,ridge_log_quad,ridge_log_linear}/E3.jsonl`（scope `size_matched`、`regime == "interpolation"`，42 folds 跨 17 types）重算：
  - 每折等權（per-fold）：`lgbm = 11.2765 ps` < `size_ratio = 12.8108 ps`（`ridge_log_quad = 14.0646`、`ridge_log_linear = 16.5545`）
  - 每 type 等權（per-type）：`size_ratio = 11.7617 ps`（→ `11.76`）< `lgbm = 15.3857 ps`（→ `15.39`）（`ridge_log_linear = 16.7697`、`ridge_log_quad = 17.5012`）
- **說明**：重算結果與主張誤差 < 0.005 ps（遠小於 ±0.05 ps 容許範圍），名次確實反轉。

### [V-C5] PASS
- **證據**：計畫 §C-4（第 302–308 行）明定主表所有 R² 一律採 macro 口徑；`src/plan_v4_metrics.py::micro_macro_metrics_v4`（第 93–112 行）先依 `cell_base` 算 R² 再等權平均；`scripts/plan_v4_m1.py:527, 544, 550, 697` 產生之 `summary.md` 僅輸出 `macro_R2`。
- **說明**：完全相符；後續 M2 總表亦須沿用同一條規則。

### [V-C6] PASS
- **證據**：`src/plan_v4_train.py:479-480, 553` 與 `src/plan_v4_baselines.py::scope_metrics:335-339`（被 `scripts/plan_v4_m1.py` 呼叫）均呼叫同一個 `micro_macro_metrics_v4(frame, floor_ps=NEAR_ZERO_PS)` 且同樣以 `cell_base` 分組。
- **說明**：函式口徑完全一致。**關鍵實作提醒**：M1 是先把全部 86 個 types 的測試預測填入全域陣列後再於 `primary`（163 cells）/ `all`（167 cells）一次呼叫 `scope_metrics`；日後撰寫 M2 聚合腳本時，**必須同樣先合併 86 個 L1 type 的測試預測並套用 `Scopes.masks` 後再統一計算 `macro_R2` 與 `macro_MAE`**，絕不可將 86 份單 type `metrics.json` 的 `test.macro` 直接取平均（否則會變成 per-type 等權且未排除 E2 校準 cell 與無 reference 列）。

### [V-C7] PASS
- **證據**：檢視 `PLAN_v4_REVISION_2026-12-11.md` 全文所有具體 R² 數字，僅 §E-3（第 426 行）引用 `0.8265`；核對 `docs/實驗進度與成果綜合報告_20261115.md:126` 表格，`Unseen-corner` 之 `Macro R² = 0.8265`（`Micro R² = 0.8966` 未混入）。
- **說明**：無任何 micro R² 混入。

### [V-C8] PASS
- **證據**：計畫 §C-3 及 `experiments/plan_v4/m1/summary.md`。
- **說明**：同意。除使用者待決的 M1-05 與幾乎免費的「照抄參考 VT 表（`k=1`）」下限外，ASAP7 E1/E2 基準已充分完整，不需再增新基準。

---

## 四、超參數調整（對應計畫 §D，`V-D1`–`V-D11`）

### [V-D1] PASS
- **證據**：`src/plan_v4_train.py` 的 `run_training`（第 336–343 行）與 `build_parser`（第 666–672 行）：`target_transform="zscore"`、`hidden_dims=(128, 128, 64)`、`lr=1e-3`、`weight_decay=1e-5`、`micro_batch=8192`、`epochs=200`、`patience=20`。
- **說明**：完全相符。

### [V-D2] PASS
- **證據**：`src/models/mlp_nldm.py:35, 45-46, 116, 121` 已支援 `dropout` 參數；`src/plan_v4_train.py:430-435, 660-684` 尚未在 CLI 與 `_new_model()` 開放 `dropout`，且 `_train_epochs:271` 固定使用 `torch.nn.MSELoss()`、無 Huber 損失與學習率排程。
- **說明**：完全相符。

### [V-D3] PASS
- **證據**：`src/plan_v4_splits.py:193-200` 先確定 `test` 遮罩，僅在非 test 列上標記 `validation`（`apply_type_validation_floor` 亦只改動 `split == "train"` 列）；`src/plan_v4_train.py:391, 538` 搭配 `--no-test` 完全不存取測試列（已由 `test_no_test_flag_never_evaluates_test_rows` 保護）。
- **說明**：E1 調參零 test 洩漏。

### [V-D4] PASS
- **證據**：逐折推演 4 個外層折（留出 $h \in \{\text{SLVT}, \text{LVT}, \text{RVT}, \text{SRAM}\}$）：內層可用集合皆為 $\text{VT\_ORDER} \setminus \{h\}$（3 個 VT），在其中固定參考 VT 並輪流留出其餘 2 個 VT 之一作為內層驗證，留出 VT $h$ 在全部 8 組內層切分中皆未出現於訓練或驗證。
- **說明**：完全相符，零 test 洩漏。

### [V-D5] FAIL
- **證據**：以 `VT_ORDER = (SLVT=0, LVT=1, RVT=2, SRAM=3)` 與參考 VT 規則逐一列舉全部 4 外層折 × 2 內層驗證 VT（共 8 組）：
  1. 外層留 `SLVT(0)`（ref=`RVT(2)`）：內層驗 `LVT(1)` ← 訓 `{RVT(2), SRAM(3)}`（外插）；內層驗 `SRAM(3)` ← 訓 `{LVT(1), RVT(2)}`（外插）。
  2. 外層留 `LVT(1)`（ref=`RVT(2)`）：內層驗 `SLVT(0)` ← 訓 `{RVT(2), SRAM(3)}`（外插）；內層驗 `SRAM(3)` ← 訓 `{SLVT(0), RVT(2)}`（外插）。
  3. 外層留 `RVT(2)`（ref=`LVT(1)`）：內層驗 `SLVT(0)` ← 訓 `{LVT(1), SRAM(3)}`（外插）；內層驗 `SRAM(3)` ← 訓 `{SLVT(0), LVT(1)}`（外插）。
  4. **外層留 `SRAM(3)`（ref=`RVT(2)`）**：內層驗 `SLVT(0)` ← 訓 `{LVT(1), RVT(2)}`（外插）；**內層驗 `LVT(1)` ← 訓 `{SLVT(0), RVT(2)}` → `0 < 1 < 2`，`LVT(1)` 被兩側包夾，屬於「內層內插（interpolation）」！**
- **說明**：每個外層折確實只有 2 個可用的內層驗證 VT，且外層內插折（`LVT`、`RVT`）的內層驗證確全為外插；但主張「內層驗證**一律**是外插」與事實不符——實際為 **7 組外插 + 1 組內插（外層留 SRAM、內層驗 LVT）**。建議將計畫 §D-3 第 346 行修正為：「8 組內層驗證中有 7 組是外插、僅外層留 SRAM 時驗證 LVT（由 SLVT+RVT 訓練）為內插；而外層內插折（LVT、RVT）的內層驗證全為外插，與測試難度不一致」。

### [V-D6] PASS
- **證據**：計畫 §D-1、§D-4：只要 8 個代表 type 調參全程 `--no-test` 只讀 validation，絕不構成 test 洩漏。
- **說明**：邏輯成立。對「每 family 1 大 1 小共 8 個 type」挑法之偏誤評估：最小一批 type（`BUFx4f/6f/12f/16f`、`HB1–4`）全庫僅 `1,176` 列（E1 僅靠保底 1 張表 25 點驗證，且在 `micro_batch=8192` 下 1 epoch 僅 1 步），雜訊極大且與大 type（如 `AO333` `740,880` 列）對學習率／batch size 的偏好截然不同。建議鎖定 8 個代表 type 時，「小 type」挑選各 family 具 2–4 sizes 的中小型主幹閘（例如 `INVBUF`: `BUF`/`INV`、`SIMPLE`: `NAND2`/`XNOR2`、`AO`: `AO21`/`AOI22`、`OA`: `OA21`/`OAI22`），避開 1,176 列單表保底 type。

### [V-D7] PASS
- **證據**：`experiments/plan_v4/m0/M0-03r/summary.md:7`：`總執行時間：973.92 s（16.23 分鐘，15 runs；單 run 32.56–128.00 s）`；`HANDOFF.md:91`：舊 Global ANN 在 GTX 1070 為 `3.33 s/epoch`（chunked）與 `2.80 s/epoch`（global）。
- **說明**：兩個基準值完全相符。

### [V-D8] FAIL
- **證據**：
  1. §D-4 表格把 H3（10 runs）與 H4（40 runs）以「全庫遍數」計數，但 L1 每 1 個全庫 run 其實要訓 **86 個獨立 type 模型**，故 H0–H4 總計需執行約 `20×8 + 320 + 384 + 860 + 3,440 = 5,164` 次模型訓練（其中 H4 的 3,440 次皆為 2-stage E2 refit）。
  2. 現行 `src/plan_v4_train.py:368` 每次啟動 CLI 都會重新載入 5,978,980 列的 `_index.parquet`（佔 1.28 GB RAM）並全表跑 `resolve_split`。若以外部腳本逐 type 呼叫 `python src/plan_v4_train.py --types <T>`，光固定啟動與讀 index 開銷約 `10 s × 5,164 ≈ 14.3 小時`，加上 H3/H4（尤其寬網路 `512×5` + `batch=2048` 與 E2 兩段 refit），總耗時估計將膨脹至 **`35–55 小時`**（超過 12–22 hr 的 2 倍上限）。
- **說明**：原估計在「直接重複呼叫單次 CLI `plan_v4_train.py`」前提下嚴重低估；**修正建議**：撰寫 `scripts/plan_v4_m2.py` 時，必須仿照 `scripts/plan_v4_m1.py::Cache` 在**單一 Python 程序內僅載入一次快取與 split** 並在記憶體內迴圈跑完 86 個 types（可立刻省下 ~14 小時 I/O 開銷），加上 H0 計時校正後，總耗時可望壓回約 **`18–30 小時`**。

### [V-D9] PASS
- **證據**：`src/plan_v4_baselines.py:161`（`RIDGE_ALPHAS = tuple(10.0 ** np.arange(-8, 2))`，共 10 個 `1e-8..1e1`）、第 225 行（`LGBM_CONFIGS` 4 組：`raw/signed_log × 63/255`）、第 234–235 行（`LGBM_MAX_ROUNDS = 5000`、`LGBM_EARLY_STOP = 100`）。
- **說明**：完全相符。

### [V-D10] PASS
- **證據**：`git log -- src/plan_v4_train.py` 顯示預設超參數早於 `2026-12-04 23:13:05`（commit `d05a8fe`）即已鎖定；檢查 `experiments/plan_v4/` 下無任何 `m2*` 目錄或 M2 test 評估檔。
- **說明**：完全相符。

### [V-D11] PASS
- **證據**：桌機實測全庫最大 type 為 `AO333` 與 `OA333`，總列數各 `740,880` 列（E2 refit 3 VT 最多 `555,660` 列、特徵 56–59 欄）。最極端設定（`512 寬 × 5 層`、`micro_batch=32768`、資料常駐 GPU）VRAM 估算：
  - 常駐張量：`555,660 × 60 × 4 B ≈ 133 MB`（X）+ `2.2 MB`（y）≈ `136 MB`
  - 參數＋梯度＋AdamW 狀態（~1.08M params × 4 × 4 B）：`~17 MB`
  - 單 batch 激活與反向圖（`32768 × 512 × 4 B × ~12`）：`~805 MB`
  - 加 PyTorch CUDA allocator overhead（`~200–400 MB`）：**峰值 VRAM 約 `1.1–1.5 GiB` << `8 GiB`**。
- **說明**：8 GB VRAM 綽綽有餘（真正瓶頸是桌機系統虛擬記憶體 Commit Charge，見 `V-T10`）。

---

## 五、里程碑（對應計畫 §E，`V-E1`–`V-E8`）

### [V-E1] PASS
- **證據**：桌機實測 `experiments/plan_v4/manifests/` 檔案數：`E1 = 10` 份、`E2 = 4` 份、`E3 = 120` 份、`E4 = 3` 份（共 137 份）；其中 E3 內 `len(type_sizes) >= 3` 者恰為 **`76` 份、涵蓋 `17` 個 types**，其餘 `44` 份為已刪減的 22 個 2-size types。
- **說明**：完全相符。

### [V-E2] PASS
- **證據**：`src/plan_v4_splits.py:100`（`"pin_cap_feature": None if corner == "TT" else "pin_cap_ref_tt"`）與桌機實測 `E4_FF.json`、`E4_SS.json`（`pin_cap_ref_tt`）、`E4_TT.json`（`None`）。
- **說明**：主張相符。**可比性評估**：是的，留 TT 沒有 pin cap 會使三折在輸入特徵維度（54 vs 55 欄）與資訊量上不對稱，且由 `experiments/plan_v4/feature_cache_reference.json:74` 可知移除 pin cap 會立刻引入 `10,584` 列特徵衝突，讓留 TT 折額外承受衝突誤差。若未來選擇補跑 E4（§E-3 第二選項），建議為留 TT 折改給 `pin_cap_ref_ff` 或三折統一採「無 pin cap」口徑以維持可比性。

### [V-E3] PASS
- **證據**：`docs/實驗進度與成果綜合報告_20261115.md:117, 126`：`Unseen-corner` 為 3 個角點 × 5 seeds = 15 runs、每角點 5 個 seed 共用同一測試集，`Macro MAE = 25.63 ± 7.70 ps`、`Macro R² = 0.8265`。
- **說明**：完全相符。

### [V-E4] FAIL
- **證據**：
  1. 前半句成立：`src/generalization_split.py:63-65` 依 `PVT_COLS` 切分，而 `src/features.py:72, 98` 直接納入該列自身的 `related_pin_cap_ff`（亦見 `src/plan_v4_features.py:20-23` 註解），確屬推論時不可得特徵之違規洩漏。
  2. **後半句（「而且洩漏的方向只會讓結果偏樂觀」）不必然成立**：在僅有 3 個共線 corner（FF/TT/SS）的跨 corner 留一折外推中，`related_pin_cap_ff` 隨 corner 的細微飄移與 `(V, T, process_code)` 高度共線。對高維神經網路而言，測試時輸入未見過分布的 `pin_cap_own` 造成的 covariate shift，可能提供微弱物理線索（偏樂觀），也同樣可能放大共線權重的外推偏差（偏悲觀）。在未做 `pin_cap_own` vs `pin_cap_ref` 消融前，無法斷言誤差方向「只會」偏樂觀。
- **說明**：建議修正計畫 §E-3（第 427 行）措辭，刪除「洩漏只會讓結果偏樂觀」，改述為「v1 含有推論不可得之留出 corner 自身 pin cap、95.46% 特徵衝突且混評 delay/transition，故數字僅作歷史動機；跨 corner 泛化受限的核心依據為『3 corner P/V/T 完全共線（$n=3$ 自由度不足）』此一資料結構事實（或低成本補跑 v4 E4 乾淨數字）」。

### [V-E5] PASS
- **證據**：核對 `docs/experiment-plan/EXPERIMENT_PLAN.md`（第 1–89、172–237 行）與計畫 §E-1、§H。
- **說明**：將 M3、M4 降為選做不會讓 §H 定案後保留的「ASAP7 跨 VT（E2）+ E1」核心主張失去證據。但更新 `EXPERIMENT_PLAN.md` 時，**以下原 C1／C2 句子必須改寫或刪除**：
  1. **標題與 Thesis statement（第 1、5 行）**：刪除「與 Sign-off 安全的 NLDM Delay 預測」、「結合經 golden 驗證的硬性物理約束與 group-disjoint conformal early/late 區間…OpenSTA path-level 驗證…安全邊界」，改寫為聚焦「無衝突特徵下之跨 VT 分層資訊泛化、基準對決與超參數調優」。
  2. **Claim C1（第 62 行）**：若 L0/L2 與 E3 降級為附錄／對照，需將 C1 的核心主張由「L0→L1→L2 階層合併 gate + E2 & E3」收斂為「E1 健全性驗證 + E2 跨 VT 多 Tier 泛化與基準對照」。
  3. **Claim C2（第 63 行）、Anti-claims A6–A8（第 76–78 行）、Storyline Blocks 3–5（第 87–89、172–237 行）**：原本全部標註為 `MUST-RUN`，須全數改標為 `OPTIONAL / FUTURE WORK`，若未實作則從正式 Thesis Claim Map 移除。

### [V-E6] PASS
- **證據**：`experiments/plan_v4/m1/summary.md:17-20, 33-36, 45-48, 49-52` 已含 `lgbm`、`ridge_log_linear`、`ridge_log_quad`、`size_ratio` 四個方法於 E3 全 76 折（34 外插 + 42 內插）之 GO 通過結果。
- **說明**：無須為 E3 再跑任何基準。

### [V-E7] PASS
- **證據**：核對 `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` §0 的 6 個凍結檔（`src/features.py`、`src/global_engine.py`、`src/metrics.py`、`src/train_global.py`、`src/evaluate_global.py`、`src/run_generalization.py`）。主線所需改動（E2 重訓、dropout/Huber/排程、M2-HPO、M2-REF）皆位於非凍結的 `src/plan_v4_train.py` 或新腳本，不需動到 6 個凍結檔、137 份 manifests 或已 commit 的 M1 結果。（註：僅選做 §G 的 sky130 遷移誤把凍結檔 `src/features.py` 列為需修改，該項已於 `V-G-S3` 判 FAIL 並標記避開。）
- **說明**：主線完全遵守凍結規範。

### [V-E8] PASS
- **證據**：計畫 §E-2（原含 ET 估 4–5 週）與 §H-2（取消 ET 必做後收斂為 2.5–3.5 週）。
- **說明**：合理，落在 ±50% 範圍內。（前提是依 `V-D8` 建議將 M2 runner 改為單程序共用 Cache，避免浪費額外 I/O 時間。）

---

## 六、整體一致性（`V-G1`–`V-G6`）

### [V-G1] PASS
- **證據**：計畫 §A–§E 與 §H 逐一對應指導教授 5 點回饋：(1) R² 擇一 → §C-4 固定 macro R²；(2) 主軸跨 VT 與跨溫度 → §A/§B（§H 更依最新回覆放寬為僅 ASAP7 跨 VT 必做）；(3) 跨 corner 已有結論 → §E-3 僅寫結論與限制；(4) 線性對照挑幾個即可 → §C-1 精簡為 4 個、§B-4 放寬 M1-05；(5) ANN 調參 → §D 完整 H0–H4 方案。
- **說明**：無一項比老師要求更嚴，回應完整。

### [V-G2] PASS
- **證據**：計畫 §B-4、§A-4、§F-1、§F-4 皆僅列選項與分析並明標為使用者決策。
- **說明**：完全相符。

### [V-G3] PASS
- **證據**：計畫 §C-4（第 302 行）與 §F 末段（第 457 行）均明載「已決定（不再列為待決）：R² 一律採用 macro R²」。
- **說明**：完全相符。

### [V-G4] PASS
- **證據**：全文檢索 `PLAN_v4_REVISION_2026-12-11.md`，僅於 §D-5 第 5 點（第 379 行）出現一次且明確聲明「沒有根據，本計畫不引用、不設為門檻」。
- **說明**：完全相符。

### [V-G5] PASS
- **證據**：計畫 §A-2 已查證列均附具體 URL；所有「待確認」項目皆歸集於文末「未能查證的部分」（第 547–555 行），且選項設計均以門檻或備案隔離風險，未將待確認項目當成無條件前提。
- **說明**：完全相符。

### [V-G6] PASS
- **證據**：`experiments/plan_v4/m1/summary.md` E2 `primary`：`vt_ratio` 為 `3.4725 / 5.8365 ps`，而所有 Tier 1（無 reference）最佳值僅 `8.4929 / 13.6442 ps`（`ridge_log_quad`）。
- **說明**：高度同意。Tier 1 僅能透過單一離散等距整數 `vt_ordinal ∈ {0,1,2,3}`（僅見 3 個訓練點）去推估第 4 個 VT 的非線性 $V_{\text{th}}$ 縮放，資訊論上幾乎不可能逼近已有同 cell 參考表與 4 顆校準 cell 的 `vt_ratio`；因此「有 reference 的 MLP」（及同 Tier 3 校準版）確為跨 VT 主軸最具勝算的必要項目。

---

## 七、補充（2026-12-12）：sky130 遷移評估（計畫 §G，`V-G-S1`–`V-G-S4`）

### [V-G-S1] PASS
- **證據**：實際查驗 `https://foss-eda-tools.googlesource.com/skywater-pdk/libs/sky130_fd_sc_hd/+/refs/heads/main/cells?format=JSON`，全部 163 個基礎 cell 目錄無任何多 VT 變體（`lvt/hvt/rvt/slvt/ulvt` 命中數為 0）。
- **說明**：`sky130_fd_sc_hd` 確為單一 VT 元件庫，無法像 ASAP7 同一套 layout 提供 4 種 VT 做跨 VT 實驗。

### [V-G-S2] PASS
- **證據**：由 V-A5 與 V-A6 實測證實，`open_pdks` / `volare` 編譯之 `sky130A/libs.ref/sky130_fd_sc_hd/lib/` 包含完整 16 個 corner：
  - 14 份標準檔：`sky130_fd_sc_hd__{ff_100C_1v65, ff_100C_1v95, ff_n40C_1v56, ff_n40C_1v65, ff_n40C_1v76, ss_100C_1v40, ss_100C_1v60, ss_n40C_1v28, ss_n40C_1v35, ss_n40C_1v40, ss_n40C_1v44, ss_n40C_1v76, tt_025C_1v80, tt_100C_1v80}.lib`
  - 2 份含 CCS noise 超集檔：`sky130_fd_sc_hd__{ff_n40C_1v95_ccsnoise, ss_n40C_1v60_ccsnoise}.lib`（兩者內部皆已證實含完整 7×7 NLDM `cell_rise`/`cell_fall` 表）。
- **說明**：實際可取得 NLDM delay 表之 corner 為全部 16 個。

### [V-G-S3] FAIL
- **證據**：全面掃描 `src/plan_v4_*.py`、`src/features.py`、`src/arc_features.py`、`src/cell_type_catalog.py`、`src/constraint_check.py`、`src/data_loader.py` 與 `scripts/plan_v4_*.py`，發現以下 **§G-3 漏列或與凍結規則衝突** 的寫死位置：
  1. **`src/features.py:14, 32, 48, 57, 65`（屬規則 0 不可修改之凍結檔！）**：§G-3 把 `features.infer_cell_base`／`infer_drive_strength` 列為需修改，但 `src/features.py` 受 `test_frozen_sources_and_baseline_untouched` 鎖死不可修改！且其 `infer_drive_strength` 只認 `[xX](\d+)`（sky130 `_1`/`_2`/`_4` 會全變 `NaN`）、`infer_vt_class` 只認 ASAP7 4 VT、`process_code` 只認 `SS/TT/FF`。改法必須寫獨立 sky130 前處理模組，不得動 `src/features.py`。
  2. **`src/data_loader.py:52-60`（`_infer_corner`）**：把 sky130 全部 16 個 corner 粗暴壓縮成 `FF`/`TT`/`SS` 三字串，將導致 `TABLE_KEY = ["cell_base", "vt_class", "corner"] + ARC_COLUMNS`（`src/plan_v4_data.py:22`）把同製程不同 `(V, T)` 的多張表混成重複鍵而全面衝突！必須改保留完整 corner ID（如 `ss_n40C_1v40`）。
  3. **`src/plan_v4_data.py:18-19` & `src/plan_v4_features.py:56-60`**：寫死 `VT_ORDER = ("SLVT", "LVT", "RVT", "SRAM")`、`CORNER_ORDER = ("FF", "TT", "SS")`，sky130 的 `vt_class="UNKNOWN"` 或 16 種 corner 會直接觸發 `raise ValueError("unknown VT or corner label")`。
  4. **`src/plan_v4_train.py:86, 112, 126`（`select_columns`）**：寫死 `exp not in ("E1","E2","E3","E4")`、`assert not (col_set & pvt_group)`（直接擋掉 §A-5 要求的連續 `V, T, process_code`！）以及 `assert "vt_ordinal" in col_set`。
  5. **`src/arc_features.py:28, 65`**：寫死 `MAX_PINS = 9`，若 sky130 複雜元件輸入超過 9 腳位會直接報錯。
  6. **`src/cell_type_catalog.py:30, 60`**：寫死檢查 `row.n_vt != len(VT_ORDER)`（4 個 VT）。
  7. **`src/constraint_check.py:27-28, 61-81`**：寫死全庫表格同形狀（見 `V-G-S4`）及 `CORNER_ORDER`/`VT_ORDER`。
  8. **`src/plan_v4_splits.py:123-129`（`l0_table_sample`）與 `scripts/plan_v4_w2.py:135`**：`l0_table_sample` 寫死每 type 必有 `4 VT × 3 CORNER × 2 = 24` 組合；`plan_v4_w2.py:135` 寫死 `.replace("_ASAP7_75t", "")`。
- **說明**：§G-3 明顯漏列上述 8 處（尤以 `src/features.py` 屬凍結檔、`_infer_corner` 壓縮 16 corner 造成鍵衝突、`select_columns` 用 assert 封死 `pvt` 群組最具破壞性）。若日後啟動 sky130 選做，建議先依上述清單補全 §G-3 並獨立建置 `sky130` 資料層，避免觸動 ASAP7 既有程式碼與凍結檔。

### [V-G-S4] FAIL
- **證據**：
  1. **E1 遮罩（`src/plan_v4_splits.py:38-50, 243-248`）與 LUT（`src/plan_v4_baselines.py:91-155`）**：**沒有寫死 7×7**，以 `sizes = np.bincount(codes)` 動態依每張表點數計算 `round(n * ratio)`（LUT 只要求已知點 `>= 3`）。
  2. **W1 檢查（`scripts/plan_v4_w1.py:72` 呼叫的 `src/constraint_check.py:20-31` `tables_as_cube`）**：**寫死了「全庫所有表必須是單一相同的矩形網格尺寸」**——第 27–28 行：`shapes = set(zip(n_slew, n_load)); if len(shapes) != 1 or not (sizes == n_slew * n_load).all(): raise ValueError(...)`。
- **說明**：只要 sky130 混有 `7×7` 與 `8` 點 index（如 `7×8` 或 `8×8`）之表格，W1 的 `constraint_check` 就會直接報錯中止（`catalog` 與 `conflict_report` 則不受影響）。若跑 sky130，須將 `tables_as_cube` 改為按表形狀分組或逐表檢查單調性。

---

## 八、補充（2026-12-13）：MLP 訓練器的 E2 重訓與 validation 保底（程式驗收，`V-T1`–`V-T10`）

### [V-T1] PASS
- **證據**：`src/plan_v4_train.py:485-534`（refit 區塊）重新估計並覆寫 `x_mean, x_std`（第 495 行）、`tf`（第 496 行）與 `model`（第 504、508 行）；隨後 `test` 區塊（第 536–560 行）以第二段 `x_mean, x_std` 標準化 `x_test_raw`（第 541 行）、以第二段 `model` 推論（第 544 行）、以第二段 `tf.inverse_transform` 還原 ps（第 545 行）；`torch.save`（第 627–641 行）亦保存第二段模型與轉換參數。
- **說明**：完全相符。

### [V-T2] PASS
- **證據**：`src/plan_v4_train.py:508` 呼叫 `_train_epochs(model, optimizer, x_refit_t, y_refit_t, micro_batch, refit_epochs)`，未傳 `x_val_t`/`y_val_t`/`patience`（皆為 `None`）；`_train_epochs`（第 255–307 行）內 `use_val = False`，跑滿 `range(1, refit_epochs + 1)` 且每 epoch 於第 290–291 行直接 `continue`，無 early stopping，未讀取任何獨立 validation 或 test 資料。
- **說明**：完全相符。

### [V-T3] PASS
- **證據**：`src/plan_v4_train.py:493-497`：`x_refit_raw = np.concatenate([x_train_raw, x_val_raw])`、`y_refit_raw = np.concatenate([y_train_raw, y_val_raw])`，重新執行 `fit_feature_normalization(x_refit_raw)` 與 `TargetTransform.fit(y_refit_raw, target_transform)`；`test_idx` 直到第 539 行才讀取。
- **說明**：只用 `train_idx ∪ val_idx`，零 test 洩漏。（微小防呆備註：若有人於 E2 誤傳診斷用 `--max-train-rows`，`x_train_raw` 會被截斷而 `x_val_raw` 未截斷；正式實驗不傳該參數故無影響。）

### [V-T4] PASS
- **證據**：`src/plan_v4_train.py:503-504` 在刪除第一段 `model, optimizer`（第 490 行）後，呼叫 `seed_everything(seed)` 再呼叫 `model, optimizer = _new_model()`。第一段中從第 363 行 `seed_everything(seed)` 到第 437 行 `_new_model()` 之間未消耗全域 `torch` RNG（`apply_type_validation_floor` 採確定性 hash，`max_train_rows` 用獨立 `np.random.default_rng`），故第二段是以與第一段逐位元相同的初始權重從頭訓練。
- **說明**：完全相符。

### [V-T5] PASS
- **證據**：對照 `scripts/plan_v4_m1.py:382-385`（Ridge 在 `train + validation` 重新標準化並套用選定 `alpha`）與第 425–431 行（LightGBM 在 `train + validation` 從頭訓練固定 `best_iteration` 輪），`src/plan_v4_train.py:486-508` 的兩段式重訓在協定層級與 M1 一致，消除了原先 2-VT vs 3-VT 的資料量不對等。
- **說明**：協定完全對齊。（細微方法學差異備註：LightGBM 固定 `best_iteration` 代表相同樹數；MLP 固定 `best_epoch` 與 `micro_batch` 時，因 3-VT 資料多 50%，大 type 的總梯度更新步數亦多 ~50%，如未來加 Cosine LR 排程請將第二段 `T_max` 對應調整。）

### [V-T6] PASS
- **證據**：`src/plan_v4_train.py:377-388` 先對完整 `index` 呼叫 `resolve_split`，當 `not is_e2` 時對完整 `index` 呼叫 `apply_type_validation_floor(index, labels, seed)`（第 380–381 行），之後才以 `parsed_types` 建立 `type_mask`（第 384–387 行），與 `scripts/plan_v4_m1.py:298-302` 的 `type_split` 完全一致。
- **說明**：完全相符。

### [V-T7] PASS
- **證據**：逐行比對 `git diff cae96c2..e1724c6 -- src/plan_v4_train.py`：第一段 `seed_everything(seed)` → `_new_model()` → `_train_epochs`（`torch.randperm(n_train, device=x_train_t.device)` → mini-batch AdamW → `_eval_mse`（`model.eval()` + `torch.no_grad()`）→ `val_mse < best_val_mse` → `no_improve >= patience` → `model.load_state_dict(stage1["best_state"])`）在運算與 RNG 消耗順序上 100% 數學等價；且 M0-03r 的 5 個 types 在 seed 11 本就有 validation tables，不受保底影響。
- **說明**：完全相符，M0 結果可重現。

### [V-T8] PASS
- **證據**：`src/plan_v4_train.py:382` 設 `refit = is_e2 and not no_test and not no_refit`（跳過時 `metrics["refit"] = {"enabled": False}`、`config["refit_train_plus_validation"] = False`，並有 `test_e2_refit_skipped_by_no_refit_or_no_test` 測試驗證）；CLI `--no-refit` help（第 682 行）與 `docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` S8 補充第 19 行均明寫 `--no-refit` 僅供診斷、**不可以用在論文要報的 E2 結果**。
- **說明**：完全相符。

### [V-T9] PASS
- **證據**：拉取 `e1724c6` 後於桌機 `nldm-v4` 環境實測：
  - `F:\ana\envs\nldm-v4\python.exe -m pytest -q tests/test_plan_v4_m1.py tests/test_plan_v4_metrics.py tests/test_plan_v4_train.py tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py` → **`79 passed in 200.79s (0:03:20)`**（`exit=0`）
  - `F:\ana\envs\nldm-v4\python.exe -m pytest -q tests/test_cached_pipeline.py::test_frozen_sources_and_baseline_untouched` → **`1 passed in 3.96s`**（`exit=0`）
- **說明**：全數通過，且所有追蹤檔與 6 個凍結檔均保持乾淨。

### [V-T10] 待確認
- **證據**：
  1. 單元測試 `tests/test_plan_v4_train.py::test_e2_refits_on_train_plus_validation_for_best_epoch` 已在桌機通過（驗證 `refit.epochs == best_epoch`、`refit.vt_classes == ["RVT", "SLVT", "SRAM"]` 與 3-VT 正規化）。
  2. 實跑桌機全量快取冒煙指令（`F:\ana\envs\nldm-v4\python.exe src/plan_v4_train.py --cache-dir F:\nldm-ann-work\data\cache\plan_v4 --manifest experiments/plan_v4/manifests/E2_LVT.json --seed 11 --types INV --epochs 30 --patience 5 --device cuda --out F:\nldm-ann-work\smoke\E2_LVT_INV_s11`，log 存於 `F:\nldm-ann-work\logs\S8_refit_smoke.log`）時，於 `src/plan_v4_train.py:377` → `src/plan_v4_splits.py:157` 發生：
     `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 114. MiB for an array with shape (5978980,) and data type <U5`（`exit=1`）。
  3. 同步量測桌機系統記憶體狀態：`Phys avail = 7.27 / 31.93 GiB`，但 **Windows 虛擬記憶體 Commit Charge 僅剩 `2.77 / 61.66 GiB`**（背景執行中的多組 `msedge` 與 `PotPlayerMini64` 佔用約 58.9 GiB Commit）；Windows 下 `import torch` 載入 CUDA DLL 約需 ~1.5 GiB Commit、加上 `pd.read_parquet` 載入 598 萬列 `_index.parquet` 佔 `1.28 GiB`，合計 ~2.8 GiB 剛好超過剩餘 `2.77 GiB` 而差 `114 MiB` 失敗。
- **說明**：此為桌機當下系統虛擬記憶體餘額不足（違反 `HANDOFF.md:58`「維持可用虛擬記憶體 ≥ 15 GB」前置條件），非程式邏輯 bug，未擅自關閉使用者瀏覽器／播放器亦未改動 `src/plan_v4_train.py`。請使用者關閉部分 Edge 分頁與 PotPlayer 釋放虛擬記憶體至 ≥ 15 GiB 後，執行以下指令即可完成補驗（亦提醒：手冊 S8 補充原指令漏寫 `--cache-dir F:\nldm-ann-work\data\cache\plan_v4`，建議補上以避免讀 C 槽 SSD）：
  ```powershell
  $log = "F:\nldm-ann-work\logs\S8_refit_smoke.log"
  cmd /c "F:\ana\envs\nldm-v4\python.exe src/plan_v4_train.py --cache-dir F:\nldm-ann-work\data\cache\plan_v4 --manifest experiments/plan_v4/manifests/E2_LVT.json --seed 11 --types INV --epochs 30 --patience 5 --device cuda --out F:\nldm-ann-work\smoke\E2_LVT_INV_s11 > $log 2>&1"
  "exit=$LASTEXITCODE"; Get-Content $log -Tail 5
  ```

---

## 總結：統計與最危險的 3 個假設

### 統計總覽（共 79 條，零合併）

| 區段 | 條數 | PASS | FAIL | 待確認 | FAIL / 待確認編號 |
|---|---:|---:|---:|---:|---|
| 一、資料與跨溫度（§A） | 16 | 14 | 1 | 1 | FAIL: `V-A6`（好消息型）；待確認: `V-A11` |
| 二、跨 VT（§B） | 16 | 15 | 0 | 1 | 待確認: `V-B15` |
| 三、對照組與 R²（§C） | 8 | 8 | 0 | 0 | — |
| 四、超參數調整（§D） | 11 | 9 | 2 | 0 | FAIL: `V-D5`, `V-D8` |
| 五、里程碑（§E） | 8 | 7 | 1 | 0 | FAIL: `V-E4` |
| 六、整體一致性 | 6 | 6 | 0 | 0 | — |
| 七、sky130 遷移評估（§G） | 4 | 2 | 2 | 0 | FAIL: `V-G-S3`, `V-G-S4` |
| 八、E2 重訓程式驗收（`e1724c6`） | 10 | 9 | 0 | 1 | 待確認: `V-T10`（桌機剩餘虛擬記憶體不足） |
| **合計** | **79** | **70** | **6** | **3** | **FAIL 6 條 / 待確認 3 條** |

### 計畫中最危險的 3 個假設

1. **假設「Tier 2 零樣本 `M2-REF`（僅靠離散等距 `vt_ordinal`）就應與 Tier 3 的 `vt_ratio`（3.47／5.84 ps）在 E2 外插折持平或勝出」**（對應 §H-3 第一條判準與 §B-3）：
   - `vt_ratio` 實際上屬於 **Tier 3**（看過 4 顆校準 cell 在留出 VT 的真實 delay，在 `SLVT`/`SRAM` 端點已知道該 VT 的實測倍率，不再是盲目外插）；而 Tier 2 的 `M2-REF` 若只吃等距整數 `vt_ordinal ∈ {0,1,2,3}`，完全不知道 `SLVT` 或 `SRAM` 距離 `RVT` 的真實物理 $V_{\text{th}}$ 跨距大小。把 Tier 2 直接拿去與 Tier 3 決戰其實「跨了 Tier」，在外插折輸給 `vt_ratio` 的機率極高。若要實現 §H-3 所寫的「**同 Tier 比較**」，必須同時把「使用同一批 4 顆校準 cell 的 Tier 3 MLP」升格為必做項目（見下方建議一）。
2. **假設「M2 全量與 H0–H4 調參（5,000+ 次 per-type 訓練）能靠單次 CLI `plan_v4_train.py --types <T>` 在 12–22 小時內跑完，且各 type `metrics.json` 可直接彙整對照 M1」**（對應 `V-D8`、`V-C6`、`V-T10`）：
   - 單次 CLI 每次都重新載入 1.28 GiB 的 598 萬列 `_index.parquet` 與 PyTorch CUDA DLL（合計近 2.8 GiB Commit Charge），不僅會多浪費 ~14 小時 I/O（總耗時破 35–55 小時），還會在桌機 Commit 餘額偏低時頻繁撞上 `MemoryError`；且若直接對 86 個單 type `metrics.json` 取平均，會因各 type 含 1–11 顆 `cell_base` 不等、未排除 4 顆 E2 校準 cell 與 `E2_RVT` 無 reference 的 1,372 列，導致口徑與 M1 `primary` 總表不一致。
3. **假設「E2 兩段式重訓在加入 Cosine LR 排程與橫跨 1,176～740,880 列的 86 個 types 上，直接固定『與 2-VT 相同的 `best_epoch`』不會造成訓練動態失配」**（對應 `V-B9`、`V-D6`、`V-T5`）：
   - 固定 `micro_batch` 下，3-VT 樣本數是 2-VT 的 1.5 倍，對大 type（如 `AO333`、`AO332`）而言，第二段實際執行的 AdamW 更新步數比第一段多 50%；若 §D-2 又引入 Cosine LR 排程，第一段以 `T_max=epochs(200)` 跑到 `best_epoch` 截斷、第二段若設 `T_max=best_epoch` 則整段學習率衰減曲線完全不同，容易造成調參選出的排程在重訓後表現退化。

---

## 九、agy 的補充想法與主線實戰建議（針對 §H「把 ASAP7 跨 VT 做好」定案）

老師在 §H 給出的方向非常精準——**「ASAP7 跨 VT 做得好，論文份量就夠」**。以這個明確目標為核心，以下是我整理出最能拉開論文深度與實驗勝算的三個具體想法：

### 1. 怎麼真正打贏 `vt_ratio`（3.47／5.84 ps）：設計「`signed_log` 殘差 `M2-REF`（Tier 2）＋ 4 顆校準 cell 物理座標／偏移校準（Tier 3）」

- **先看清 `vt_ratio` 為什麼強、弱點在哪裡**：
  `vt_ratio` 強在用 `delay_ref` 吸收了 95% 以上的 cell 拓樸與 `(slew, load)` 曲面變化，但它的物理死穴是**在同一個 `(family, corner, rise/fall)` 內強迫所有拓樸與全部 7×7 格點共用單一常數倍率 $k_{\text{vt}}$**。在 7nm FinFET 低壓角點（尤其是 SS 0.63 V，過驅動電壓 $V_{DD} - V_{\text{th}}$ 逼近臨界區）時，多輸入串聯堆疊閘（stack effect，如 `AO333`、`NAND4`）與小 slew／輕負載格點對 $\Delta V_{\text{th}}$ 的靈敏度遠大於單級 `INVxp33`，這正是常數倍率法無法消除的結構性誤差（也是 `vt_ratio` 在 E2 外插 P99RE 仍高達 `126.95%`、內插仍達 `52.14%` 的原因！）。
- **Tier 2 `M2-REF`（零留出 VT 樣本）的建議架構**：
  不要讓 MLP 輸入 `delay_ref` 卻去預測原始 `zscore(y)`；改在 `signed_log` 域直接預測**相對參考 VT 的 log 殘差**：
  $$\Delta u = \text{signed\_log}(y) - \text{signed\_log}(y_{\text{ref}})$$
  同時將 `signed_log(y_ref)` 作為輸入特徵之一，還原為 $\hat{y} = \text{inverse\_signed\_log}(\text{signed\_log}(y_{\text{ref}}) + \Delta \hat{u})$。好處是：網路初始輸出 $\Delta \hat{u} \approx 0$ 時天然落在 Tier 2 下限（`k=1` 照抄參考表），梯度尺度跨 1–500 ps 高度均勻，MLP 能專心學「拓樸、stack 結構、`when`、slew、load 如何調製 VT 縮放倍率」。
- **強烈建議把 Tier 3 MLP 從「選做」升為「必做」（幾乎零額外成本，正面對決 `vt_ratio`！）**：
  既然 `vt_ratio` 用了 4 顆校準 cell（`INVxp33`、`NAND2xp33`、`AOI21xp33`、`OAI21xp33`）的留出 VT 資料，建議對 MLP 也做**完全同 Tier 3 資訊量**的兩種極輕量版本：
  1. **Zero-retrain 校準版（後處理對齊）**：直接拿訓練好的 Tier 2 `M2-REF` 在那 4 顆校準 cell 上計算 24 組 `(family, corner, rise/fall)` 的中位數殘差偏移 $\delta_{\text{cal}} = \text{median}(\Delta u_{\text{true}} - \Delta \hat{u}_{\text{Tier2}})$，推論時加上 $\delta_{\text{cal}}$（評分一樣排除這 4 顆校準 cell，163 cells 同場比較）。這等於「**用 4 顆校準 cell 補上真實 $\Delta V_{\text{th}}$ 跨距，再用 MLP 補上 `vt_ratio` 做不到的跨拓樸／slew／load 非均勻修正**」，無須重訓就有極高機會在內插與外插同時壓低 MAE 與 P99RE！
  2. **連續物理 VT 座標版（取代等距 `vt_ordinal`）**：將原本假設四個 VT 等距的 `vt_ordinal ∈ {0,1,2,3}`，改為用 4 顆校準 cell 算出的該 VT 相對參考 VT 的實測平均 $\log k_{\text{vt}}$（訓練 VT 用各自的實測 $\log k_{\text{vt}}$，留出 VT 用這 4 顆校準 cell 估出的 $\log k_{\text{vt}}$，完全不碰被評分的 163 顆 cell！）。這直接修正了「四種 VT 並非等距」的物理失真，同時回答了 §B-3 末段提出的消融問題。

### 2. 撰寫 `scripts/plan_v4_m2.py` 批次訓練器的 4 項關鍵工程規格（防 OOM、省 14 小時、保口徑一致）

在開跑 M2（§H-2 順序 2–4）前，與其用 shell 迴圈反覆啟動 `src/plan_v4_train.py`，建議直接寫一個與 `scripts/plan_v4_m1.py` 同架構的 `scripts/plan_v4_m2.py`：
1. **單程序常駐 `Cache` 跑 86 types**：一次載入 `x_mmap`、`y`、`_index.parquet` 與每 seed 的 `split`，在記憶體內迴圈訓完 86 types，直接砍掉 ~14 小時重複讀檔與 Python/CUDA 啟動成本，讓 H0–H4 回到 18–30 小時可控區間。
2. **`_index.parquet` 字串欄位立即轉 `category`**：目前 598 萬列 `_index.parquet` 以未壓縮字串讀入吃 `1.28 GiB` RAM（這也是今天 `V-T10` 差 114 MiB 撞上 `_ArrayMemoryError` 的主因）；讀入後把 `cell_base`, `vt_class`, `corner`, `family`, `topology_type`, `output_pin`, `related_pin`, `timing_sense`, `timing_type`, `when`, `table_type` 轉為 `category`（或只留所需欄位），可將索引記憶體從 `1.28 GiB` 壓縮至 **`~100 MB` 以下（省 >10 倍）**！
3. **全域合併預測後套用 `Scopes` 並存 `.npz` + `per_cell.csv`**：L1 訓完 86 types 後，將測試列預測填入同一張完整測試陣列（存於 `F:\nldm-ann-work\data\cache\plan_v4\m2_preds\`），呼叫與 M1 **一模一樣的 `Scopes.masks` 與 `scope_metrics`** 計算 `primary`（163 cells）與 `all`（167 cells）的 `macro_MAE`、`macro_R2`、`macro_P99RE_pct`，並輸出 `per_cell.csv` 與 `.jsonl`，就能無縫重用 M1 的 GO 稽核邏輯並直接計算 163-cell paired bootstrap 95% CI。
4. **桌機開跑前自動檢查可用 Commit Charge**：仿照 `plan_v4_preflight.py` 檢查剩餘虛擬記憶體（例如 `< 10 GiB` 先警告），避免長時間掛機中途才因系統虛擬記憶體耗盡中斷。

### 3. 論文敘事與實驗呈現的兩個加分點

1. **把本次 `V-B11` 的 LightGBM 實測結果寫成論文亮點分析**：
   表內（E1）最強的 LightGBM（1.21 ps）一到跨 VT（E2）就崩到 `19.23 / 21.02 ps`，而我們直接拿 `.npz` 逐點比對證實：它在內插折高達 **98.6%–99.2% 的點與相鄰訓練 VT 真值差不到 2 ps（MAE 僅 0.28–0.36 ps）**——亦即樹模型在離散物理軸上退化為「直接照抄鄰近 VT 的表」，連對兩側 VT 取平均內插都做不到！將這個定量證據與免費的 **Tier 2 下限（`k=1` 照抄參考 VT 表）** 並列呈現，可以極有說服力地說明為何跨 VT 特性化必須使用連續可微模型（線性多項式／MLP），而非單純套用表格最強的 GBDT。
2. **補一個明確的「Cosine LR 與 Refit 步數」對齊原則再做 H1/H2 調參**：
   若 §D-2 要測試學習率排程，建議先在 H0 試跑驗證「固定 LR vs `ReduceLROnPlateau`／按總 step 數對齊的 Cosine 排程」在 E2 兩段式 refit 下的穩定性，避免出現「Stage 1 選到 Cosine 排程表現最好，但 Stage 2 壓縮 `T_max=best_epoch` 後反而不如固定 LR」的假象。
