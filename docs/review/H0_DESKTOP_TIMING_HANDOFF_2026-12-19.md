# H0 計時試跑：給桌機 agent 的執行指令（2026-12-19）

> 目的：量出 L1 MLP 在桌機（GTX 1070）上的實際訓練時間與 VRAM，特別是**最大的 type**與**兩段式 refit**，用來重估 M2-05（E2 全 86 types × 5 seeds）與 M2-10（調參）要跑幾小時。
> 這是**計時**，不是實驗。**H0 的分數不得拿來做任何決定**（選設定、調參、比較方法）。

## 0. 規則（先讀）

1. 先 `git fetch && git pull --rebase`，確認在 `plan-v4` 分支，HEAD 含 `6ecf8ae` 或更新。
2. 使用跑 M0-03r 與 M1 的同一個 conda 環境（有 torch、CUDA）。
3. **不得修改任何程式、設定或超參數。** 下面的設定是 M0-03r 鎖定組，不要調。
4. 所有輸出寫到 `F:\nldm-ann-work\h0_2026-12-19\`，**不要寫進 repo 的 `experiments/`**。
5. 不要執行 `ridgeplus --open-test`、不要重跑 M1 任何方法。
6. 遇到失敗（OOM、錯誤、超時）：**原樣記錄並停止該項**，不要自行改設定重試。
7. 不要替使用者決定任何事；回報事實即可。
8. 結果檔只放 `docs/review/H0_RESULT_agy_2026-12-19.md`（見第 4 節）。push 前先 `git fetch && git pull --rebase`，不要 force push。

## 1. 固定環境（每個 PowerShell 視窗都要先設）

```powershell
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
```

（未限制時 OpenBLAS 執行緒互搶，曾慢 6–8 倍；見 HANDOFF。）每次執行前把 `nvidia-smi` 的輸出存起來，確認沒有其他程式佔用 GPU。

## 2. 要跑的 4 個 run

共同設定（M0-03r 鎖定組）：

```
--target-transform zscore --hidden-dims 128 128 64 --lr 1e-3 --weight-decay 1e-5
--micro-batch 1024 --epochs 3000 --patience 150 --device cuda --seed 11
```

| # | 目的 | manifest | `--types` | 預期 |
|---|---|---|---|---|
| H0-a | 小 type 基準 | `experiments/plan_v4/manifests/E2_SLVT.json` | `INV` | 數分鐘 |
| H0-b | 中型 type | 同上 | `NAND2` | 十到數十分鐘 |
| H0-c | **最大 type + 兩段式 refit** | 同上 | `AO333` | 可能數小時 |
| H0-d | 最大 type，E1 單段 | `experiments/plan_v4/manifests/E1_seed11_r50.json` | `AO333` | 同上量級 |

指令範本（H0-a；其餘換 manifest 與 `--types`、`--out`）：

```powershell
python src/plan_v4_train.py `
  --manifest experiments/plan_v4/manifests/E2_SLVT.json `
  --seed 11 --types INV `
  --target-transform zscore --hidden-dims 128 128 64 --lr 1e-3 --weight-decay 1e-5 `
  --micro-batch 1024 --epochs 3000 --patience 150 --device cuda `
  --out F:\nldm-ann-work\h0_2026-12-19\H0-a_E2_SLVT_INV_s11 `
  2>&1 | Tee-Object F:\nldm-ann-work\h0_2026-12-19\H0-a.log
```

- 若 `--cache-dir`／`--cache-stem` 需要指定，沿用 M1 在桌機使用的值（`data/cache/plan_v4` 與 M1 相同的 stem）。
- **不要加 `--no-test`、`--no-refit`**：E2 要含 refit 才是真正的耗時。
- 依序跑 H0-a → b → c → d，一次一個（不要並行，會互相拖慢計時）。
- **H0-c 與 H0-d 設單項上限 4 小時**；超過就中止並記錄「已跑多久、跑到哪個 epoch」。
- 若 `AO333` 不是最大的 type 名稱（以 cache 實際列數為準），改用列數最大者，並在回報中寫明。

## 3. 每個 run 要記錄的欄位

從各 run 的 `metrics.json`、`config.json` 與 log 取出，**直接引用數字，不要估算**：

- 訓練列數（`n_train_rows`、`n_val_rows`、`n_test_rows`）、參數量（`n_params`）
- stage 1：`epochs_run`、`best_epoch`、`stage1_hit_epoch_cap`（若為 true 要特別標出）、`sec_per_epoch`、`train_seconds`
- stage 2（E2 refit）：refit 的 epoch 數與耗時
- `total_seconds`、`gpu_peak_vram_mib`
- 啟動到開始訓練的資料載入時間（log 中第一個 `[cache]` 到第一個 epoch 的間隔）
- `nvidia-smi` 的 GPU 使用率（訓練中取 3 個樣本）與 CPU 使用率（是否被單執行緒資料搬運卡住）
- 其他程序佔用情況

另外各跑一次：

```powershell
python scripts/plan_v4_m2.py aggregate --help
```

確認 `plan_v4_m2.py` 能在桌機環境載入（只做 `--help`，**不要**對 H0 的輸出跑 aggregate，因為 H0 只有 1 個 type，不是完整的 86 type 組）。

## 4. 回報

寫 `docs/review/H0_RESULT_agy_2026-12-19.md`（繁體中文），內容：

1. **環境**：GPU、驅動、torch／CUDA 版本、執行緒設定、HEAD commit、是否有其他程序佔用。
2. **結果表**：4 個 run × 上列欄位。
3. **異常**：失敗、中止、超時、`stage1_hit_epoch_cap=true`、記憶體不足的原文錯誤訊息。
4. **未做／無法判定**的項目。
5. **不要**寫建議、不要寫「應該用什麼設定」、不要寫結論性的時數估計（由 Claude 與使用者依你的原始數字推算）。

然後 `git add docs/review/H0_RESULT_agy_2026-12-19.md`、commit、`git fetch && git pull --rebase`、`git push`。輸出資料夾 `F:\nldm-ann-work\h0_2026-12-19\` 保留，不要刪除。

## 5. 驗收（Claude 收到後檢查）

- 4 個 run 的耗時、VRAM、best_epoch 與 `stage1_hit_epoch_cap` 都有原始數字。
- `AO333`（或實際最大 type）的兩段式 refit 耗時有被量到。
- 執行緒已固定為 4，且記錄在報告中。
- 沒有修改程式、沒有動 `experiments/`、沒有開任何 test 結果做決定。

## 6. 之後（不屬於這次任務，僅供參考）

Claude 會用這些數字推算：M2-05（E2，86 types × 5 seeds）與 E1 的總 GPU 時數、M2-10 調參可以開多大；再決定是否需要借用 GPU 伺服器。
