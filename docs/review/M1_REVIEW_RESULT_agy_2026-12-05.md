# agy 審查結果：PLAN v4 M1（2026-12-05）

使用者轉貼的 agy 審查 FAIL 項目，原文照錄。逐項處理見 `M1_REVIEW_FIXES_2026-12-05.md`。

1. #2（FAIL）VT Ratio .npz 殘留校準 cell 預測：scopes 已正確排除校準 cell，但 nldm_ann/scripts/plan_v4_m1.py:432-435 寫入供後續配對比較的 .npz、n_predicted 與 check.mae_finite 仍保留校準 cell 的有限預測值，應先將 cells 對應列設為 np.nan。
2. #14（FAIL）LightGBM 漏設 bin_construct_sample_cnt：nldm_ann/src/plan_v4_baselines.py:211-215 未覆寫預設 200,000，而 AO333、OA333 等 6 個大 types 列數達 27.7 萬～55.5 萬列，會依 seed 隨機抽樣建直方圖，違反「不抽樣確定性」與 E2 跨 seed 共用計算的前提（加入 "bin_construct_sample_cnt": 1_000_000 並傳入 lgb.Dataset(..., params=p) 即可）。
3. #16（FAIL）RidgeFit 數值零空間風險：nldm_ann/src/plan_v4_baselines.py:188-205 在 quad 含必然共線欄位（如 is_rise / table_cell_rise / table_cell_fall）時對 z.T @ z / n 做 eigh 且未截斷零空間，條件數平方後在 alpha = 1e-8 有捨入放大風險；改為 thin SVD + 零空間奇異值門檻即可消除。
4. #17（FAIL）Recorder 中斷續跑一致性：nldm_ann/scripts/plan_v4_m1.py:180-223 的 _per_cell.csv 早於 .jsonl append 且 .npz 非原子寫入，中斷重跑可能造成 _per_cell.csv 重複列或半行 JSON 錯誤。
5. #18（FAIL）summary GO 檢查補強：nldm_ann/scripts/plan_v4_m1.py:522-552 應移除掩蓋重複 run_id 的 drop_duplicates、檢查全部指標有限性、驗證 .npz 的 rows 等於完整 manifest test 列（防止 --types 子集混入），並核對主比較 scope（含 E2 primary、E3 size_matched）與 n_cells 不變量。
6. #19（FAIL）補齊關鍵風險測試：於 nldm_ann/tests/test_plan_v4_m1.py 補上 test 標籤下毒、E2 pin_cap_own 下毒與部分 reference 缺席、共線 RidgeFit、以及 Recorder 續跑／summary 異常攔截測試。
