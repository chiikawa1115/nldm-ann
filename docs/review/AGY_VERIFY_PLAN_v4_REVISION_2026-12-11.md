# 給 agy 的驗證清單：PLAN v4 修訂計畫（2026-12-11）

- 受審文件：`docs/PLAN_v4_REVISION_2026-12-11.md`
- 分支：`plan-v4` @ `cae96c2`
- 你的角色：驗證想法與主張，不寫程式、不改任何檔案、不 commit。
- 請逐條回報，不要合併。外部事實請實際開網頁或原始檔，不要憑記憶判定。
- 先前「M2 MLP 會落在 0.8–1.3 ps」的預估沒有根據，本次審查請不要引用它當通過標準。

## 回報格式

每條一段：

```
[編號] PASS / FAIL / 待確認
證據：<檔案路徑:行號、表格中的數字、或網址與你看到的原文>
說明：<FAIL 或待確認時，寫出與主張不符之處，以及你建議的修正>
```

- PASS：你親自看到證據，且符合通過標準。
- FAIL：證據與主張矛盾。
- 待確認：找不到足夠證據，或需要桌機／使用者／老師才能回答。請寫明還缺什麼。

最後請附一段總結：FAIL 幾條、待確認幾條，以及你認為計畫中最危險的 3 個假設。

---

## 一、資料與跨溫度（對應計畫 §A）

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-A1 | ASAP7 鎖定的 lib 是 60 份 = 5 families × 4 VT × 3 corners | `data/asap7_sources.json` 的 `files` | 共 60 筆；每個 (vt_class, corner) 恰好 5 筆；corner 只有 FF、TT、SS |
| V-A2 | 三個 corner 的條件是 FF 0.77 V／0 °C、TT 0.70 V／25 °C、SS 0.63 V／100 °C，`nom_process` 都是 1 | `data/external/asap7/asap7sc7p5t_INVBUF_RVT_{FF,TT,SS}_nldm_220122.lib` 第 56–58 行；桌機上請抽查另外兩個 VT 的 lib | 數值完全相符；其他 VT 的同 corner 也相同 |
| V-A3 | 在這 60 份 lib 中，溫度、電壓、製程三者完全共線，沒有任何兩份 lib 只差溫度 | 由 V-A1、V-A2 推論；桌機可對 parquet 的 `corner`、`nom_voltage_v`、`nom_temperature_c` 取 distinct | distinct 組合恰好 3 組 |
| V-A4 | v4 主線特徵不選 `nom_voltage_v`、`nom_temperature_c`、`process_code` | `src/plan_v4_features.py` 的 `PVT_COLUMNS`；`src/plan_v4_train.py::select_columns` 的 assert | pvt 群組不會出現在任何實驗選到的欄位 |
| V-A5 | sky130_fd_sc_hd 的 timing 目錄有 16 個 corner，名稱如計畫 §A-2 所列 | <https://foss-eda-tools.googlesource.com/skywater-pdk/libs/sky130_fd_sc_hd/+/refs/heads/main/timing> | 16 個 corner 名稱逐一相符（另有 1 個 common 檔） |
| V-A6 | `ff_n40C_1v95` 與 `ss_n40C_1v60` 只有 ccsnoise 檔，沒有一般 NLDM lib | 同上網址；也請查 open_pdks 或 OpenROAD-flow-scripts 的 sky130hd 平台是否另有提供 | 明確回答「有／沒有」可用的 NLDM `.lib`，並附路徑 |
| V-A7 | sky130 沒有任何 (製程, 電壓) 組合具備 3 個以上溫度；同一 (P, V) 有 2 個溫度的組合為 tt/1.80、ss/1.40、ff/1.65（加上 ss/1.60、ff/1.95 視 V-A6 而定） | 由 V-A5 的清單逐一配對 | 配對結果與計畫相符 |
| V-A8 | sky130 的 25 °C 只出現在 tt/1.80 V | 同上 | 相符 |
| V-A9 | ASAP7 的電晶體模型是 BSIM-CMG、以 HSPICE 語法提供，ngspice 不能直接讀 | <https://github.com/The-OpenROAD-Project/asap7> 的模型目錄與 README；ngspice 手冊 | 找到官方 repo 中的模型檔與其格式；能否直接在 ngspice 執行請標明證據等級（官方文件／使用者回報／無） |
| V-A10 | 找不到任何開源 characterizer（CharLib、xcell、lctime、libretto 等）在 ASAP7 上成功產出 lib 的公開紀錄 | 各工具的 repo、issue、論文 | 若你找到成功案例，判 FAIL 並附連結（這會降低選項 (a) 的風險） |
| V-A11 | ASAP7 公開的 SPICE 模型含可用的溫度相依性，改變模擬溫度會得到合理的 delay 變化 | 模型檔中的溫度參數；ASAP7 原始論文（`docs/literature/pdf/2016_Clark_ASAP7.pdf`） | 計畫把這條標為「待確認」。請給出你能找到的最強證據 |
| V-A12 | GF180MCU 7-track lib 的 corner 也是「ff／ss 各有 −40 與 125 °C、tt 只有 25 °C」的結構 | <https://foss-eda-tools.googlesource.com/globalfoundries-pdk/libs/gf180mcu_fd_sc_mcu7t5v0> 的 `liberty/` 目錄 | 列出完整檔名清單並判定 |
| V-A13 | 選項 (b) 的主張邊界正確：可主張「未見 (P, V, T) 組合」與「同 (P, V) 由一個溫度推另一個」，不可主張溫度內插 | 計畫 §A-3、§A-5 的邏輯 | 你找不到反例；若認為可主張的範圍更窄或更寬，請說明 |
| V-A14 | 選項 (c)（只用 ASAP7 三個 corner）不能支持任何「跨溫度」主張 | 由 V-A3 推論 | 邏輯成立 |
| V-A15 | 回饋第 2 點（要跨溫度）與第 3 點（跨 corner 不再延伸）在 ASAP7 上互相衝突，需要向老師確認 | 計畫 §A-4 第 1 點 | 你同意這是必須先問的問題；或指出計畫誤解了老師的意思 |
| V-A16 | `data/processed/sky130hd_tt.parquet` 是由現有 parser 產生的，表示 sky130 lib 可被現有流程解析 | `scripts/`、`src/data_loader.py`、`data/sources.json` 中與 sky130 有關的部分 | 找到產生該檔的程式路徑；並評估 v4 特徵（`when`、arc 角色、cell 命名解析）移植到 sky130 的工作量是否如計畫所估 4–6 天 |

## 二、跨 VT（對應計畫 §B）

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-B1 | E2 的 MLP 輸入不含留出 VT 自己的 pin cap | `src/plan_v4_splits.py::e2_manifests`；`src/plan_v4_train.py::select_columns`；`experiments/plan_v4/manifests/E2_*.json` 的 `pin_cap_feature` | 留 RVT 時為 `pin_cap_ref_vt_lvt`，其餘三折為 `pin_cap_ref_vt`；`pin_cap_own` 與 `related_pin_cap_missing` 被 assert 擋下 |
| V-B2 | M1 的 Ridge 與 LightGBM 在 E2 用的是同一套欄位選擇 | `scripts/plan_v4_m1.py` 第 311–318 行 | 確實呼叫 `select_columns(cache.meta["groups"], manifest)` |
| V-B3 | `base_other` 群組內沒有任何欄位能間接洩漏留出 VT 的身分或其 delay（例如與 VT 相關的衍生量） | `src/plan_v4_features.py::column_groups`；`src/features.py::build_feature_frame`；`experiments/plan_v4/feature_cache_reference.json` 的欄位清單 | 逐欄檢查後沒有發現；有疑慮的欄位請列出 |
| V-B4 | `pin_cap_ref_vt` 對每一列取的是同一 cell、同一 pin、同一 corner 在 RVT 的值 | `src/plan_v4_features.py::reference_pin_caps` | merge key 為 `cell_base`、`related_pin`、`corner` |
| V-B5 | 驗證 VT 永遠不是留出 VT，也不是參考 VT | `src/plan_v4_splits.py::validation_vt` | 4 折 × 5 seeds 逐一列出驗證 VT，全部符合 |
| V-B6 | M1 基準在 E2 選完超參數後用 3 個 VT 重訓 | `scripts/plan_v4_m1.py` 的 `refit` 分支（約第 382、425 行）；`docs/PLAN_v4_M1_RUNBOOK_2026-12-05.md` 第 41 行；任一 E2 結果紀錄的 `refit_train_plus_validation` | E2 紀錄中該欄為 true |
| V-B7 | 現行 `run_training` 沒有重訓，E2 的 MLP 最終只用 2 個 VT 訓練 | `src/plan_v4_train.py::run_training` | 程式中找不到把 validation 併回訓練的路徑 |
| V-B8 | 由 V-B6、V-B7 可知，若不修改，E2 的 MLP 與基準訓練資料量不對等，且「內插折」對 MLP 可能實際是外插 | 以留 LVT、驗證 SLVT 為例推演訓練集的 VT 組成 | 推演結果與計畫 §B-2 一致 |
| V-B9 | 計畫建議的修法（固定 epoch 數為各驗證折最佳 epoch 的中位數，再用 3 個 VT 重訓）不會用到 test 資訊 | 計畫 §B-2 | 邏輯成立；若你認為有更穩妥的做法請提出 |
| V-B10 | E2 數字：`vt_ratio` 3.47／5.84、`ridge_log_quad` 8.49／13.64、`ridge_log_linear` 15.21／19.31、`lgbm` 19.23／21.02（primary scope，內插／外插，macro MAE，ps） | `experiments/plan_v4/m1/summary.md` | 四捨五入後相符 |
| V-B11 | LightGBM 在 LVT 與 RVT 兩折的 MAE 幾乎相同但 MAPE 不同，表示它等於照抄相鄰 VT 的表 | `experiments/plan_v4/m1/lgbm/` 的逐折紀錄與預測檔 | 兩折 MAE 差距很小；並請直接比對 lgbm 預測與相鄰訓練 VT 同格點的實際值，回報吻合程度 |
| V-B12 | E2 的 Ridge／LightGBM 有效獨立結果是每折 2 個，不是 5 個 | `summary.md` 開頭說明；`validation_vt` 的輪替規則 | 相符 |
| V-B13 | Tier 分級的定義沒有把不同資訊量的方法放在同一欄比較 | 計畫 §B-3 的表 | 每個方法推論時實際使用的資訊與所屬 Tier 一致；`vt_ratio` 的校準 cell 確實不列入評分 |
| V-B14 | 「照抄參考 VT 表」（k=1）是合法的 Tier 2 下限，不使用留出 VT 的任何資料 | `src/plan_v4_baselines.py::reference_values`、`predict_vt_ratio` | 邏輯成立 |
| V-B15 | M1-05 的四個選項敘述與文獻一致，且計畫沒有替使用者選定 | `docs/literature/READING_PLAN_2026-12-05.md`；LIBMixer §4.1.3、Tang 2025、Klemme 2020 的 PDF | 選項 (i)–(iii) 的描述沒有曲解原文；計畫 §B-4 與 §F-4 沒有出現推薦 |
| V-B16 | 「以 cell 為單位的 paired bootstrap」比「seed 標準差」更適合 E2 的信賴區間 | 計畫 §B-3；M1 已存的 per-cell 結果是否足以支援 | 你同意，或提出更合適的統計方法 |

## 三、對照組與 R²（對應計畫 §C）

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-C1 | E1 數字：`lgbm` 1.21、`lut_linear` 1.98、`ridge_log_quad` 9.66、`lut_linear_logaxes` 10.01、`ridge_log_linear` 16.80 | `experiments/plan_v4/m1/summary.md`（scope `all`） | 相符 |
| V-C2 | `ridge_log_linear` 在 E1、E2 都不優於 `ridge_log_quad`；`lut_linear_logaxes` 在 E1 不優於 `lut_linear` | 同上 | 相符，因此移到附錄不會漏掉任何一項最佳結果。注意：E3 外插 `ridge_log_linear` 27.59 優於 `ridge_log_quad` 29.55，請確認計畫把這點留在附錄討論即可 |
| V-C3 | 主表保留的 4 個方法涵蓋：業界做法、線性回歸、最強 tabular、有 reference 的業界做法 | 計畫 §C-1 | 你認為沒有缺少口試一定會問到的對照 |
| V-C4 | E3 內插若改為每 type 等權平均，`size_ratio` 11.76 < `lgbm` 15.39，名次與每折等權（11.28 vs 12.81）相反 | 由 `experiments/plan_v4/m1/` 的 E3 逐折紀錄重算 | 重算結果相符（容許 ±0.05 ps） |
| V-C5 | **主表所有 R² 都是 macro 口徑**（每個 cell 先算 R² 再等權平均），所有方法、所有實驗一致；micro R² 只在附錄或不報 | 計畫 §C-4；`src/plan_v4_metrics.py::micro_macro_metrics_v4`；`scripts/plan_v4_m1.py` 的 `SUMMARY_METRICS` 與 `macro_R2` 欄；日後 M2 的 summary 與論文表格 | 計畫中沒有任何主表使用 micro R²；M1 `summary.md` 的 R² 欄確為 `macro_R2`；M2 之後的每份結果表也請用同一條檢查 |
| V-C6 | macro R² 的計算方式在 M1 與 MLP 訓練程式中一致（同一函式、同一 group 欄 `cell_base`、每折內計算後再對折與 seed 平均） | `src/plan_v4_metrics.py`；`src/plan_v4_train.py`；`scripts/plan_v4_m1.py::summarize` | 兩邊都以 `cell_base` 分組並用同一函式 |
| V-C7 | 計畫引用的 R² 數字都是 macro R² | 計畫全文（例如 v1 unseen-corner 0.8265）對照 `docs/實驗進度與成果綜合報告_20261115.md` | 每個 R² 數字都能對到來源中的 macro 欄；若有 micro 混入判 FAIL |
| V-C8 | 除 M1-05 與「照抄參考表」外，ASAP7 的 E1／E2 不需要新的基準 | 計畫 §C-3 | 你同意，或指出缺少的對照 |

## 四、超參數調整（對應計畫 §D）

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-D1 | 現行預設值是 `hidden_dims=128-128-64`、`lr=1e-3`、`weight_decay=1e-5`、`micro_batch=8192`、`epochs=200`、`patience=20`、`zscore` | `src/plan_v4_train.py::run_training` 與 `build_parser` | 相符 |
| V-D2 | 模型類別已支援 dropout，但 CLI 尚未開放；Huber 與學習率排程需要加程式 | `src/models/mlp_nldm.py`；`src/plan_v4_train.py` | 相符 |
| V-D3 | E1 的調參不會接觸 test 點 | `src/plan_v4_splits.py::resolve_split`、`validation_table_mask` | 驗證列與測試列互斥；選擇只依 validation |
| V-D4 | E2 的內層 leave-one-VT-out 完全不使用留出 VT | 計畫 §D-3 | 推演 4 個外層折的內層組合，留出 VT 從未出現在訓練或驗證 |
| V-D5 | 每個外層折只有 2 個可用的內層驗證 VT，且內層驗證一律是外插 | 以 `VT_ORDER = SLVT, LVT, RVT, SRAM` 與參考 VT 規則逐折列舉 | 列舉結果相符；若有任何一折出現內層內插，請指出 |
| V-D6 | 「在 8 個代表 type 上調參，再套用到 86 個 type」不構成洩漏，只是可能不是最佳 | 計畫 §D-1、§D-4 | 邏輯成立；請評估代表 type 的挑法是否有偏 |
| V-D7 | 時間預算的兩個基準值正確：M0-03r 15 runs 共 973.92 s（單 run 32.56–128.00 s）；舊 Global ANN 在 GTX 1070 約 2.80–3.33 s／epoch | `experiments/plan_v4/m0/M0-03r/summary.md` 第 7 行；`HANDOFF.md` 第 89–93 行 | 相符 |
| V-D8 | H0–H4 合計約 12–22 小時的外推合理 | 計畫 §D-4；可用 V-D7 的數字與各 type 列數自行估算 | 你的估算落在同一量級（0.5 倍到 2 倍之內）；否則給出你的估計 |
| V-D9 | 調參對等表中基準的設定數正確：Ridge α 10 個（1e-8 到 1e1）、LightGBM 4 組（raw／signed_log × 63／255）、早停上限 5000 輪、耐心 100 | `src/plan_v4_baselines.py` 的 `RIDGE_ALPHAS`、`LGBM_CONFIGS`、`LGBM_MAX_ROUNDS`、`LGBM_EARLY_STOP` | 相符 |
| V-D10 | 「調參前」的設定在看到任何 M2 test 結果之前就已鎖定 | git 歷史中 `src/plan_v4_train.py` 預設值的 commit 時間；repo 中是否已有 M2 test 結果 | 目前沒有任何 M2 test 結果存在 |
| V-D11 | 8 GB VRAM 足以容納搜尋空間中最大的設定（512 寬 × 5 層、最大 type 約 74 萬列、資料常駐 GPU） | 以 M0-04 與 HANDOFF 的 VRAM 實測外推 | 你的估算低於 8 GB；否則指出需要限制的設定 |

## 五、里程碑（對應計畫 §E）

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-E1 | E1、E2、E3、E4 的 manifests 都已存在且可沿用 | `experiments/plan_v4/manifests/` | 檔案齊全（E1 10 份、E2 4 份、E3 120 份、E4 3 份）；並確認 E3 中屬於 17 個「3 個尺寸以上」type 的恰為 76 份，其餘是已刪減的 2-size types |
| V-E2 | E4 manifests 在留 FF／SS 時用 `pin_cap_ref_tt`、留 TT 時不用 pin cap | `src/plan_v4_splits.py::e4_manifests` | 相符。另請評估：留 TT 時沒有 pin cap 輸入，是否會讓三折不可比 |
| V-E3 | v1 跨 corner 數字為 unseen-corner macro MAE 25.63 ps、macro R² 0.8265，3 corner × 5 seeds，5 個 seed 共用同一測試集 | `docs/實驗進度與成果綜合報告_20261115.md` 第 117–141 行 | 相符 |
| V-E4 | v1 的跨 corner 實驗有 pin cap 洩漏，而且洩漏的方向只會讓結果偏樂觀 | 舊流程 `src/features.py`、`src/generalization_split.py`、`src/run_generalization.py`；`src/plan_v4_features.py` 第 20–23 行的註解 | 確認舊特徵用的是該列自己的 pin cap；並判斷「偏樂觀」的推論是否成立 |
| V-E5 | 把 M3、M4 降為選做，不會讓保留下來的主張失去證據 | `docs/experiment-plan/EXPERIMENT_PLAN.md` 的 Claim Map；計畫 §E-1 | 新主軸（跨 VT、跨溫度）的每個主張都有對應的保留項目；請指出原 C1／C2 中哪些句子必須改寫或刪除 |
| V-E6 | E3 改為附錄後，不需要為 E3 再跑任何基準 | `experiments/plan_v4/m1/summary.md` 的 E3 列 | 4 個方法 × 76 折都已存在 |
| V-E7 | 計畫沒有要求修改 6 個凍結檔、既有 manifests 或已 commit 的 M1 結果 | 計畫全文；`docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md` §0 的規則 | 需要改程式的項目（E2 重訓、調參入口、dropout／Huber／排程）都落在非凍結檔；若任何一項必須動到凍結檔判 FAIL |
| V-E8 | 總工時約 4–5 週（不含選做）的估計合理 | 計畫 §E-2 | 你的估計在 ±50% 內；否則指出被低估的項目 |

## 六、整體一致性

| 編號 | 主張 | 去哪裡驗證 | 通過標準 |
|---|---|---|---|
| V-G1 | 計畫逐點回應了老師的 5 點回饋 | 計畫 §A–§E 對照 5 點回饋 | 每一點都有對應段落，且沒有做得比老師要求的更嚴（第 4 點是放寬） |
| V-G2 | 計畫沒有替使用者決定 M1-05 的定義，也沒有替使用者選定跨溫度路線 | 計畫 §B-4、§A-4、§F | 兩處都只有選項與建議，並明標為使用者決策 |
| V-G3 | R² 採 macro 已寫成「已決定」，不在待決清單中 | 計畫 §C-4、§F 末段 | 相符 |
| V-G4 | 計畫沒有引用「MLP 會落在 0.8–1.3 ps」當作預期或門檻 | 計畫全文 | 只在 §D-5 出現一次，且是聲明不引用 |
| V-G5 | 計畫中標為「已查證」的外部事實都有網址，標為「待確認」的沒有被當成前提使用 | 計畫 §A-2 與「未能查證的部分」 | 相符；若有任何建議實際上依賴待確認事項，請列出依賴關係 |
| V-G6 | 「有 reference 的 MLP」是讓 ANN 在跨 VT 主軸有機會勝出的必要項目 | 計畫 §B-3；`summary.md` 的 E2 數字 | 你同意這個判斷，或提出 ANN 在 Tier 1 就能逼近 `vt_ratio` 的理由 |

## 補充（2026-12-12）：sky130 遷移評估（計畫 §G）

| ID | 要驗證的主張 | 看哪裡 | 通過標準 |
|---|---|---|---|
| V-G-S1 | sky130 `fd_sc_hd` 只有單一 VT，無法做跨 VT | SkyWater PDK 文件／cell 清單 | 找不到同一 cell 的多 VT 版本 → PASS |
| V-G-S2 | 16 個 corner 可從 open_pdks／volare 產生的 sky130A `libs.ref/sky130_fd_sc_hd/lib/` 取得 NLDM `.lib`；兩個 ccsnoise corner 是否有 NLDM 版 | 外部來源 | 列出實際可取得的 corner 清單 |
| V-G-S3 | §G-3 列出的寫死 ASAP7 位置完整，沒有漏列 | `src/plan_v4_*.py`、`src/features.py`、`src/arc_features.py`、`scripts/plan_v4_*.py` 搜尋 `ASAP7`／`asap7`／`_75t`／`VT_ORDER`／`7` 等 | 若發現漏列位置，回報檔名與行號 |
| V-G-S4 | E1 遮罩與 W1 檢查是否假設 7×7 表格 | `src/plan_v4_splits.py`、`scripts/plan_v4_w1.py` | 回報是否寫死格點數 |

## 補充（2026-12-13）：MLP 訓練器的 E2 重訓與 validation 保底（程式驗收）

改動檔案：`src/plan_v4_train.py`、`tests/test_plan_v4_train.py`、`docs/PLAN_v4_DESKTOP_PIPELINE_2026-12-04.md`（S8 補充）。依據：`EXPERIMENT_PLAN.md` 共用規範「E2 refit」與「小 type 的 validation 保底」（皆為 2026-12-05 鎖定）。

| ID | 要驗證的主張 | 看哪裡 | 通過標準 |
|---|---|---|---|
| V-T1 | E2 的 test 只用第二段（train＋validation、3 個 VT）模型評估 | `run_training` 的 refit 區塊與 test 區塊 | test 用的 model、`x_mean/x_std`、`tf` 都是第二段的 |
| V-T2 | 第二段訓練剛好 `best_epoch` 個 epoch，沒有 early stopping，也沒有讀任何 validation 或 test 資料 | `_train_epochs` 呼叫參數 | 相符 |
| V-T3 | 第二段重新估 normalization 與 target transform，且沒有用到 test 列 | refit 區塊 | 只用 `train_idx ∪ val_idx` |
| V-T4 | 第二段用同一個 seed 從頭初始化（不是接著第一段的權重訓練） | `seed_everything(seed)` 與 `_new_model()` | 相符 |
| V-T5 | 和 M1 的重訓方式一致（Ridge 重新標準化；LightGBM 固定 `best_iteration` 輪） | `scripts/plan_v4_m1.py` 368–437 行 | 沒有方法間不對等 |
| V-T6 | 保底只用在 E1/E3/E4，且在 `--types` 篩選前對整份 index 套用，與 M1 的 `type_split` 相同 | `run_training` 開頭；`plan_v4_m1.py::type_split` | 相符 |
| V-T7 | 重構後第一段訓練行為不變（RNG 順序、early stopping、best state 載回） | `_train_epochs` 與舊迴圈比較（`git diff`） | 數學上等價；M0 已有結果可重現 |
| V-T8 | `--no-test` 時不做重訓（調參流程不受影響）；`--no-refit` 只作診斷 | 程式與手冊 | 相符，且手冊明寫 `--no-refit` 不可用於論文結果 |
| V-T9 | 測試通過 | `python -m pytest -q tests/test_plan_v4_*.py` | 筆電實測 79 passed；請在桌機 `nldm-v4` 環境再跑一次 |
| V-T10 | 桌機冒煙測試 | 手冊 S8 補充的指令 | `refit` 等於 `best_epoch`、`vt_classes` 為 3 個 VT、test 有值 |
