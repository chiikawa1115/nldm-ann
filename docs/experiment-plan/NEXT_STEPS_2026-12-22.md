# 下一步實驗計畫（2026-12-22）

> 狀態：第 3、4 節已於 2026-12-22 由使用者鎖定，REF-T3 已改為必做；其餘為提案。鎖定決策（macro R²、E2 必做、5 個核心對手、δ=10%、逐 seed refit、Ridge+ B/C 不開 test、不做假設檢定）都沒有更動。標「提案」的項目要使用者確認後才生效。
> 數字來源：`experiments/plan_v4/m1/summary.md`、`experiments/plan_v4/m1/*/E2.jsonl`、`docs/review/H0_RESULT_agy_2026-12-19.md`。
> 除非另註，E2 數字都是 `primary`、兩個驗證 VT 等權（EXPERIMENT_PLAN S1）。`summary.md` 主表是 3:2 加權，所以 Ridge+ A 外插在那裡是 11.28，這裡是 11.32。

## 結論

**下一步是在桌機跑 L1 MLP 的正式訓練：M2-05（E2，跨 VT）和 M2-02（E1），然後做 M2-10 小規模調參與 REF-T3（有 reference＋校準的 MLP）。** 對手的數字已經齊全，論文唯一缺的核心證據是 MLP 結果，其他工作都不該排在它前面。

批次啟動腳本已經存在，不必重寫：`scripts/plan_v4_m2_batch.py`（2026-12-22 新增，與 `src/plan_v4_train.py` 的配套修改和測試檔一起 commit 到 `plan-v4`）。下一個動作是在桌機 `git pull`，再做小型試跑。

**REF-T3 已由選做改為必做（使用者 2026-12-22 同意）。** 核心對手中，L1 MLP 是唯一沒有 reference 表的學習式主角；只跑它，輸給 `vt_ratio` 時分不出是模型不行還是資訊太少。REF-T3 與 `vt_ratio` 用同一批資訊，才能回答這個問題。做法見第 5 節。

開跑前還有兩件事要先寫定，因為看到 test 結果之後才寫就失去意義：M2-10 的候選清單（第 3 節），以及三種結果情境的判讀門檻（第 4 節）。

## 1. 開跑前檢查

### 1.1 從程式碼查證的事實

| 問題 | 查證結果 |
|---|---|
| `plan_v4_train.py` 的預設值 | `micro_batch=8192`、`epochs=200`、`patience=20`，**與鎖定的 S3 不同**（1024／3000／150）。直接呼叫時一定要自己帶參數。其餘預設（128-128-64、lr 1e-3、wd 1e-5、zscore）與 S3 相同 |
| `--types` 省略 | 把 86 個 type 的資料合起來訓練**一個**模型，不是 L1 |
| `--types A B` 或 `A,B` | 同樣是 A、B 合訓**一個**模型，不會逐 type 迴圈。L1 必須一次只給一個 type；彙總器遇到一個 run 有多個 type 會直接拒絕 |
| 批次腳本 `plan_v4_m2_batch.py` | 逐 type 各訓練一個模型；預設值就是 S3；同一組 (manifest, seed) 只載入一次索引；自動把執行緒設為 4 |
| 續跑 | 重下同一行指令即可。設定相同且已完成的 run 會略過，設定不同則中止 |
| 失敗處理 | 單一 type 失敗會寫入 `failures.jsonl` 後繼續，最後 exit code 為 1 |
| 輸出目錄 | `RUNS_ROOT/<manifest>/s<seed>/<type>/`，與 `plan_v4_m2.py aggregate` 相容 |
| 防止誤開 test | 設定偏離 S3 又沒加 `--no-test` 或 `--open-test` 時，會拒絕執行 |
| 測試 | 2026-12-22 在筆電執行 `tests/test_plan_v4_m2_batch.py` 與 `tests/test_plan_v4_train.py`：34 passed（CPU、合成資料）。**尚未在桌機 GPU 與真實快取上跑過** |

### 1.2 檢查清單

1. 筆電：程式與測試已 commit／push（2026-12-22）。每個 run 的 `config.json` 會記錄 commit，所以桌機不要在有未提交修改時開跑。
2. 桌機：`git pull`，確認 `git status` 沒有未提交的程式修改；重跑上述兩個測試檔。
3. 試跑（只看驗證，放獨立目錄）：

```powershell
$W = "F:\nldm-ann-work"
python scripts/plan_v4_m2_batch.py --exp E2 E1 --runs-root $W\runs\mlp_l1 --cache-dir $W\data\cache\plan_v4 --dry-run
python scripts/plan_v4_m2_batch.py --exp E2 --manifests E2_SLVT --seeds 11 --types INV NAND2 --no-test `
  --runs-root $W\runs\smoke --cache-dir $W\data\cache\plan_v4
```

4. 試跑驗收：
   - dry-run 列出 25 組（E2 4 折 × 5 seeds，加 E1 5 份）。
   - 兩個 run 都完成；`config.json` 的 `types` 只有一個，設定等於 S3。
   - `epochs_run`／`best_epoch` 與 H0 相同或很接近（INV 165／15、NAND2 191／41）。這只用來確認程式改動沒有改變行為，不看分數。
   - 重跑同一行時顯示 `already finished 2`。
5. 關閉 Windows 睡眠與自動更新重開機；**批次執行期間不要 `git pull`**（續跑時不會比對 commit，會混到不同版本）。
6. 第 3 節的候選清單與第 4 節的門檻已鎖定並 commit，看到 M2 test 分數後不得更改。

### 1.3 還缺的工程工作（只列規格）

批次腳本已涵蓋逐 type 迴圈、續跑、失敗紀錄與目錄相容。剩下三件：

- **M2-10 選參彙整腳本**（必做，很小）：輸入為各候選的 runs-root；**只讀** `metrics.json` 的 `validation` 欄；依第 3 節規則輸出每個外層折的分數表與選中的設定（json）。遇到缺 run、type 不齊或設定不一致就中止。需附一個測試：竄改 `test` 欄後，選參結果不變。
- **E2 等權表補上 P99RE 與 macro R²**（很小，可併入 M5-01）：`plan_v4_m1.py summary` 的等權表目前只有 macro MAE。從各方法的 `E2.jsonl` 依（折、驗證 VT）先平均，再等權合併，主表三個指標才是同一口徑。
- **`stage1_hit_epoch_cap` 清單**（可併入 M5-01）：彙總器已把它寫進 `info.types_hit_epoch_cap`，只需整理成表。

## 2. 執行順序、run 數與驗收

| 步驟 | 內容 | 訓練次數 | 時間推估 | 驗收 |
|---|---|---:|---|---|
| 0 | 1.2 的檢查與試跑 | 2 | 約 0.5 天人工 | 見 1.2 |
| 1 | seed 11 先跑完 E2 四折與 E1 一份 | 344＋86 | 約 3–6 h | 沒有失敗；用 `[group]` 實測時間重估總時數 |
| 2 | 用步驟 1 的輸出試跑彙總器，寫到暫存目錄 `$W\m1_check` | 0 | 未測 | 顯示 `scored 5 new` 與 `5/25 groups present`；E2 四折的 `primary` 都是 163 cells。**通過才進步驟 3** |
| 3 | 其餘 4 個 seeds（同一指令拿掉 `--seeds 11`） | 1,376＋344 | 見下方 | `failures.jsonl` 內的 run 都已重跑成功；共 25 組 |
| 4 | 正式彙總與總表 | 0 | 未測 | `--require-complete` 通過；`M1 SUMMARY PASS`；E2 `primary` 為 163 cells |
| 5 | 撰寫並測試選參彙整腳本（1.3 第一項；可在步驟 3 執行期間於筆電完成，桌機等步驟 3 跑完再 `git pull`） | 0 | 未估 | 竄改 `test` 欄的測試通過；已 commit |
| 6 | M2-10 選參（`--no-test`） | 7 組 × 4 折 × 2 驗證 VT × 8 types＝448 | 約 1–3 h，上限約 10 h | 每折產出一組選中的設定 |
| 7 | 只重跑設定有變的外層折（`--open-test`），再彙總 | 每折 430 | 每折約 1.5–5 h | `mlp_l1_tuned` 共 20 組；調參前後並列 |
| 8 | REF-T3：程式與測試在步驟 3 期間於筆電完成；E2 四折 × 5 seeds，預設設定 | 1,720 | 訓練量約等於 M2-05，開發時間未估 | `ref_t3` 共 20 組；評分為 `primary` 163 cells；校準 cell 不在訓練與驗證列中 |
| 9 | M5-01 誤差分析 | 0 | 3–4 週（既有排程） | 圖表齊全 |

E2 共 1,720 個兩段式 run，E1 共 430 個 run。

**為什麼要有步驟 2**：1.2 的試跑帶 `--no-test`，不經過 refit、不寫 `test_pred.npz`；H0 也沒有執行 `aggregate`。彙總器因此從未在真實快取加真實 MLP 輸出上跑過，而它遇到 y_true 不符、列不符、manifest 雜湊不同或缺 type 都會中止。先用一個 seed 驗證，若問題出在訓練器的存檔內容，只需重訓 430 個 run，不是全部。兩個 type 的試跑無法代替，因為缺 type 就會中止。這一步會印出 test 分數，所以第 3、4 節必須先 commit。

**時間怎麼估的（不確定性大）**：H0 最大 type 的速率約 1.7–1.8 µs／列／epoch，乘上全部 86 types 的列數，再假設平均 epoch 數：

- E2：平均 160–300 epochs 時約 6–17 h（含 refit）；平均 500 epochs 時約 32 h。
- E1：平均 1,000–1,450 epochs 時約 7–10 h；全部跑滿 3,000 時約 21 h。
- 訓練以外的開銷（讀資料、推論、存檔）未計入；依 H0 每個 run 約 4–15 s（E2）推算，E2 約再加 2–7 h。共用索引後應較低，但沒有量過。

整體與交接檔粗估的 20–40 h 大致相符。H0 只測了 4 個 run，步驟 1 完成後要用實測值取代這裡的估計。

**步驟 1–4 的指令**（每次新開 PowerShell 視窗都要先執行第一行；`$W` 是空的時候，run 會寫到錯的位置，續跑也對不上）：

```powershell
$W = "F:\nldm-ann-work"
# 步驟 1；步驟 3 用同一行但拿掉 --seeds 11
python scripts/plan_v4_m2_batch.py --exp E2 E1 --seeds 11 --runs-root $W\runs\mlp_l1 --cache-dir $W\data\cache\plan_v4
# 步驟 2：先確認第 3、4 節已 commit；不加 --require-complete，也不要對 m1_check 跑 summary（缺基準，必定 FAIL）
python scripts/plan_v4_m2.py aggregate --runs-root $W\runs\mlp_l1 --exp E1 E2 `
  --cache-dir $W\data\cache\plan_v4 --out-root $W\m1_check
Get-Content $W\m1_check\mlp_l1\E2.jsonl | ConvertFrom-Json |
  ForEach-Object { "$($_.run_id) $($_.scopes.primary.macro.n_groups)" }   # 應為 4 行，都是 163
# 步驟 4
python scripts/plan_v4_m2.py aggregate --runs-root $W\runs\mlp_l1 --exp E1 E2 --require-complete `
  --cache-dir $W\data\cache\plan_v4 --out-root $W\m1
python scripts/plan_v4_m1.py summary --cache-dir $W\data\cache\plan_v4 --out-root $W\m1
```

**步驟 6–7 的指令**：

```powershell
$W = "F:\nldm-ann-work"
# 步驟 6：7 組候選，各用獨立的 runs-root；中斷後重跑整段即可續跑
$types = "INV","BUF","NAND2","XNOR2","AO21","AOI22","OA21","OAI22"
$cand = [ordered]@{
  C0 = "--hidden-dims 128 128 64 --lr 1e-3 --weight-decay 1e-5"
  C1 = "--hidden-dims 64 64 --lr 1e-3 --weight-decay 1e-5"
  C2 = "--hidden-dims 256 256 128 --lr 1e-3 --weight-decay 1e-5"
  C3 = "--hidden-dims 128 128 64 --lr 3e-4 --weight-decay 1e-5"
  C4 = "--hidden-dims 128 128 64 --lr 3e-3 --weight-decay 1e-5"
  C5 = "--hidden-dims 128 128 64 --lr 1e-3 --weight-decay 1e-3"
  C6 = "--hidden-dims 256 256 128 --lr 3e-4 --weight-decay 1e-3"
}
foreach ($c in $cand.Keys) {
  $opt = $cand[$c] -split " "
  python scripts/plan_v4_m2_batch.py --exp E2 --seeds 11 23 --types $types $opt --no-test `
    --runs-root $W\runs\m2_10\$c --cache-dir $W\data\cache\plan_v4
}
# 步驟 7：每個設定有變的折各跑一次。此例假設 E2_SRAM 選中 C1，折名與三個超參數要換成實際結果
python scripts/plan_v4_m2_batch.py --exp E2 --manifests E2_SRAM --hidden-dims 64 64 --lr 1e-3 --weight-decay 1e-5 `
  --open-test --runs-root $W\runs\mlp_l1_tuned --cache-dir $W\data\cache\plan_v4
# 步驟 7 彙總：順序不能反（原因見第 3 節）
python scripts/plan_v4_m2.py aggregate --runs-root $W\runs\mlp_l1_tuned --method mlp_l1_tuned --exp E2 `
  --cache-dir $W\data\cache\plan_v4 --out-root $W\m1     # 應顯示 scored 5×變動折數
python scripts/plan_v4_m2.py aggregate --runs-root $W\runs\mlp_l1 --method mlp_l1_tuned --exp E2 --require-complete `
  --cache-dir $W\data\cache\plan_v4 --out-root $W\m1     # 只補沒變的折，兩次合計 20 組
python scripts/plan_v4_m1.py summary --cache-dir $W\data\cache\plan_v4 --out-root $W\m1
```

四折都沿用 C0 時，步驟 7 不必執行，調參後結果就是 `mlp_l1`。

注意事項：

- `aggregate` 要明寫 `--exp E1 E2`。預設含 E3，搭配 `--require-complete` 會因缺 E3 而失敗。
- `summary` 不會檢查 MLP 的 run 數是否齊全，所以完整性要靠 `--require-complete`。
- 先確認 `$W\m1` 內已有全部 M1 結果（含 `ref_copy`、`ridge_plus_A`），總表才會並列。
- 某些 type 觸及 3,000 epochs 上限時，依 S3 不得稱為收斂。數字照留、列出清單，不臨時加 epoch。

**報告方式**：E2 主表用 `primary`、兩個驗證 VT 等權，四折分列；P99RE 與 macro R² 也用等權（1.3 第二項）。summary 的 SD 混合了 seed 與驗證 VT 兩種變異，表下要註明，且不可與 Ridge 的 SD 並列比較。

## 3. M2-10 候選與選參規則（已鎖定，使用者 2026-12-22 確認；尚無任何 M2 test 結果）

| 代號 | 隱藏層 | lr | weight decay | 目的 |
|---|---|---|---|---|
| C0 | 128-128-64 | 1e-3 | 1e-5 | 預設（S3） |
| C1 | 64-64 | 1e-3 | 1e-5 | 較小網路 |
| C2 | 256-256-128 | 1e-3 | 1e-5 | 較大網路 |
| C3 | 128-128-64 | 3e-4 | 1e-5 | 較低學習率 |
| C4 | 128-128-64 | 3e-3 | 1e-5 | 較高學習率 |
| C5 | 128-128-64 | 1e-3 | 1e-3 | 較強正則化 |
| C6 | 256-256-128 | 3e-4 | 1e-3 | 大網路配低學習率與強正則化 |

其他設定（batch、epoch 上限、patience、zscore）固定。只調 Tracker 列出的三項：學習率、寬度、weight decay。

**代表 type（沿用 REV §D-4）**：INV、BUF、NAND2、XNOR2、AO21、AOI22、OA21、OAI22。都不是最大的 type，選出的設定對 AO333 這類大 type 未必最佳，要列為限制。

**選參規則**

1. 每個外層折各自選參。只用該折的兩個驗證 VT（seeds 11 與 23 剛好各對應一個），**不得合併四折選參**，因為某折的驗證 VT 就是別折的 test VT。
2. 分數＝8 個 type 的驗證 macro MAE 等權平均，再對兩個驗證 VT 等權平均。
3. 最佳候選相對 C0 的改善未達 2%，該折就沿用 C0。
4. 一律加 `--no-test`，每個候選用獨立的 runs-root。C0 也用 `--no-test` 重跑，避免去讀含 test 欄位的 M2-05 輸出。
5. 不在 E1 預篩，不看 E2 test，不參考 H0 分數，跑完後不追加候選。
6. E1 維持預設設定，不調參。

**調參後的彙總**：設定有變的折放在新的 runs-root，先以 `--method mlp_l1_tuned --exp E2` 彙總並確認這些折的 5 個 seeds 都已記錄（指令見第 2 節步驟 7）；再用同一方法名彙總預設的 runs-root 並加 `--require-complete`，它只會補上沒變的折。順序不能反，否則變動的折會被預設結果佔用。主表並列 `mlp_l1` 與 `mlp_l1_tuned`。

**限制**：8 組內層切分中 7 組是外插、只有 1 組是內插（REV §D-3），選出的設定可能偏保守。

## 4. 結果情境決策表（已鎖定，使用者 2026-12-22 確認；尚無任何 M2 test 結果）

內插、外插**分開判定**，用 `primary`、驗證 VT 等權的 macro MAE，以調參後的最終設定為準，同時附報 P99RE。

| 情境 | 內插（ps） | 外插（ps） | 論文說法 | 後續 |
|---|---|---|---|---|
| A 接近 `vt_ratio` | ≤ 3.82 | ≤ 6.42 | 「MLP 的 macro MAE 落在 `vt_ratio` 的 1.10 倍以內；兩者資訊層級不同，MLP 推論時不用 reference 表，也不用目標 VT 樣本」 | 做 M5-01。檢查 4 折與 family 是否一致，不加實驗 |
| B 勝 Ridge+ A，但不接近 `vt_ratio` | 3.82–4.18 | 6.42–11.32 | 「資訊較少的 MLP 優於使用 reference 表的線性殘差模型，但仍不如 4 顆校準 cell」 | 同上。討論校準資料的價值 |
| C 只勝 `ridge_log_quad`（不在原三情境內，但很可能發生） | 4.18–8.52 | 11.32–13.64 | 「在推論時不用 reference 的條件下，非線性模型有增益；有 reference 時，簡單方法更準」 | 主要貢獻寫成資訊層級比較。REF-T2 對這個情境最有解釋力 |
| D 都輸 | ≥ 8.52 | ≥ 13.64 | 「在只有 4 個離散 VT 的資料下，MLP 沒有優於二次特徵的線性模型」；定位為評估協定與基準研究 | 先查 capped types、最差 type 與驗證／test 落差。只修程式錯誤，不加調參，不延長實驗 |

- 3.82／6.42 是 1.10 × `vt_ratio`（3.4725／5.8365）。δ=10% 原本鎖定的是 Tier 3 的 ANN 對 `vt_ratio`；這裡借給 Tier 1 的 MLP 只作描述，**不能**寫成「持平」或「相當」。
- 4.18／11.32 與 8.52／13.64 是 Ridge+ A 與 `ridge_log_quad` 的等權值。
- 上表只判讀 Tier 1 的 L1 MLP。**REF-T3 另外對 `vt_ratio` 判定**（S6 已鎖定的 δ）：macro MAE ≤ 3.82（內插）／6.42（外插）為「持平」；低於 3.47／5.84 且差距大於 `macro_MAE_sd` 才寫「優於」；高於 3.82／6.42 寫「在相同資訊下，MLP 沒有帶來增益」。
- 兩個 regime 可能落在不同情境，照實分開寫。MLP 與對手的差距小於 `summary.md` 中該 MLP 方法、該 regime 的 `macro_MAE_sd` 時，不寫「優於」，改寫「差距在 MLP 各 seed 結果的變異範圍內」。這個 SD 混合 seed 與驗證 VT 兩種變異，只當描述用的門檻，不是檢定。
- MAE 與尾端排名可能不同：Ridge+ A 的 P99RE（34.8%／88.1%）比 `vt_ratio`（52.1%／126.9%）低。不能只憑 MAE 說某方法全面最好。
- E1 的對手是 `lgbm` 1.21 與 `lut_linear` 1.98 ps。MLP 在 E1 輸給 `lgbm` 不影響主軸，照實報告。

**口試前要準備的一個比較**：驗證報告（`docs/review/FABLE_REVIEW_VERIFY_RESULT_agy_2026-12-18.md` 約 L600–620）顯示，內插折直接取兩側相鄰 VT 的平均，macro MAE 就有 4.09（LVT）／4.54（RVT）ps，與 Ridge+ A 的 4.38／3.99 同量級，且遠低於 `ridge_log_quad` 的 7.58／9.46。這個做法不必訓練、不必校準，口委很可能問到。它要用到同一 cell 在兩側 VT 的表，不屬於 Tier 1。

## 5. 文獻精讀帶來的調整

| 調整 | 來源 | 等級 |
|---|---|---|
| Ridge+ A 一律稱「依 LIBMixer 改編」；signed-log 殘差與二次特徵寫成本研究的設計。引用 delay 時不可用 8.21 個百分點（那是 Power；Timing 為 1.77→0.24） | LIBMixer p.4 §4.1.3、p.5 表 5 | 必做（寫作） |
| 主表加一欄「目標 VT 所需資料」：MLP、Ridge+ A、k=1 為零；`vt_ratio` 為 4 顆 cell | Bai 2024 p.6 表 3 的資料量對照 | 必做（不需新實驗） |
| 四折分列，內插與外插不合併 | Klemme 2020 p.6 圖 6；Klemme 2021 p.7 圖 6 圖說；Ma 2023 p.6 | 必做（已在規格內） |
| M5-01 用既有預測檔把 SRAM 折殘差依 rise/fall 分開。動機是 RVT→SRAM 的 Vtsat 絕對值，NMOS 增加 0.08 V（0.17→0.25）、PMOS 只增加 0.04 V（0.16→0.20）。純屬事後描述，不得用於調參 | ASAP7 p.8 §6.1、p.9 表 3–4 | 選做，約半天 |
| 附錄附報有號誤差（偏樂觀或悲觀） | Klemme 2020 p.8 圖 10 | 選做，不需重訓 |
| MLP 輸給 ridge 有先例，但資料規模不同，不能用來預測本研究結果 | Tang 2025 p.5 §4.2.1、圖 4 | 只寫進討論 |
| 回應「要維護幾十到幾百個模型」的批評（L1 是 86 個） | Ma 2023 p.2 | 只寫進討論 |
| 用不確定度挑選校準 cell；用連續 Vth 或功函數取代 VT 序號 | Bai 2024；Klemme 2021 p.6；Ma 2023 p.3 | 未來工作 |

**REF-T3（有 reference＋4 顆校準 cell 的 MLP）：必做。** 依 EXPERIMENT_PLAN S12：

- 基底預測為 `k_vt × delay_ref`，與 `vt_ratio` 使用同一批校準 cell、同樣 24 組 `k_vt`；L1 MLP 只學剩下的殘差，輸入加上 `log k̂_vt`。
- 訓練與驗證都排除 4 顆校準 cell 的列；評分範圍與 `vt_ratio` 相同。
- 留出 VT 只能使用校準 cell 的資料，並用竄改測試確認其餘列的標籤不影響模型。
- reference VT 自己的列殘差恆為 0，第一階段只有一個 VT 帶殘差資訊，列為限制。採單向配對，不做 S12 的雙向候選。
- 採預設設定，不另外調參。殘差用 ps 差或比值，實作時先寫進規格，看 test 前定案。

**REF-T2（有 reference、零校準的 MLP）：維持選做**，時間有餘才做。它回答的是另一個問題：同樣只有 reference 時，MLP 是否比 Ridge+ A 好。

- 理由：Ridge+ A 用了 reference 表，L1 MLP 沒用。兩者的差距混合了「模型種類」和「資訊量」，無法回答「同樣有 reference 時，MLP 是否比線性模型好」。LIBMixer 本身也是有 reference 的神經網路，同層級的對應是 REF-T2。
- 最小做法（提案）：學習目標與 Ridge+ A 相同，即 signed-log 域的 reference 殘差；reference 值不當輸入。這樣兩者只差在模型種類，也避開「reference VT 自己的列等於給答案」的問題。
- 仍有的限制：reference VT 自己的列殘差恆為 0，第一階段又只有 {reference, 另一個 VT}，所以只有一個 VT 帶殘差資訊。預定比照 Ridge+ A，把這些列留在訓練集當零點錨點，並在論文列為限制；不另做 paired-VT 設計。Tracker 要求設計前先解決這一點，因此要使用者一併確認（第 6 節第 4 項）。
- 成本：在上述處理方式已確認的前提下，程式與測試粗估 2–4 天（沒有實測依據），訓練量約等於再跑一次 E2。REF-T3 的程式大多可以沿用。
- 代價：與 REF-T3 都做時，會再壓縮 3 月底到 4 月的緩衝，而且會多一個方法要解釋。

## 6. 需要使用者決定的事

| # | 事項 | 建議 |
|---|---|---|
| 1 | 是否 commit／push 批次腳本、訓練器修改與測試 | **已同意（2026-12-22）** |
| 2 | 鎖定第 3 節的 7 組候選與選參規則 | **已鎖定（2026-12-22）** |
| 3 | 鎖定第 4 節門檻與判讀規則，含把 10% 容許差以描述方式用在 Tier 1 MLP | **已鎖定（2026-12-22）** |
| 4 | S13：REF-T2 執行與否的判準 | 只看時程、不看分數：「2027-03-31 前完成 M2-05、M2-10 與 REF-T3 才做；程式加測試超過 5 個工作天，或 2027-04-15 前未開跑，就停止並列未來工作」。同時確認第 5 節的零點錨點做法。在此之前不跑 M1-07，因為它用到 test 標籤 |
| 5 | 「相鄰 VT 平均」是否放進論文 | 放在 E2 結果的補充說明或附錄，標為事後診斷，不列入 5 個核心對手。不放也可以，但口試要有答案 |
| 6 | LIBMixer 圖 2 的 batch norm 位置 | 請再看一次 PDF p.3。精讀認為 reference 直接連到加號、batch norm 在 Mixing Layer 內，與 `RIDGEPLUS_SPEC.md` §2.2 的紀錄不同。不影響已跑的結果，只影響論文描述 |
| 7 | 學校截止日、與老師談範圍和題目 | 1 月底前完成，題目候選見論文框架檔 |

Tracker 與 EXPERIMENT_PLAN 已於 2026-12-22 同步 REF-T3 與 M2-00、M2-H0、M2-02、M2-05 的狀態。尚未更新：`RIDGEPLUS_SPEC.md` §6.2 仍寫預設變體 C（實際鎖定 A）。
