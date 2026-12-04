# FAILED: S1 (`scripts/plan_v4_w2.py`)

- **時間**：2026-12-04 22:33:16 ~ 22:33:35 (+08:00)，耗時 19.19 秒
- **分支 / Commit**：`plan-v4` @ `6f6f897`
- **主機環境**：`F:\ana\envs\nldm-v4\python.exe`（Windows 32 GB RAM；失敗當下 `FreePhysicalMemory` 約 9.63 GB、`FreeVirtualMemory` 約 8.37 GB / `TotalVirtualMemorySize` 61.66 GB）
- **Exit code**：`1`

## 執行指令

```powershell
cmd /c "F:\ana\envs\nldm-v4\python.exe scripts/plan_v4_w2.py > experiments/plan_v4/m0/logs/S1_plan_v4_w2.log 2>&1"
```

## 完整錯誤訊息

```text
Traceback (most recent call last):
  File "C:\Users\User\claude_project\nldm-ann\scripts\plan_v4_w2.py", line 166, in <module>
    main()
  File "C:\Users\User\claude_project\nldm-ann\scripts\plan_v4_w2.py", line 84, in main
    rows = load_delay_rows(args.parquet)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\User\claude_project\nldm-ann\src\plan_v4_data.py", line 135, in load_delay_rows
    df = df[df["family"].isin(MAINLINE_FAMILIES)].reset_index(drop=True)
         ~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\frame.py", line 4369, in __getitem__
    return self._getitem_bool_array(key)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\frame.py", line 4431, in _getitem_bool_array
    return self.take(indexer, axis=0)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\generic.py", line 4089, in take
    new_data = self._mgr.take(
               ^^^^^^^^^^^^^^^
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\internals\managers.py", line 1090, in take
    return self.reindex_indexer(
           ^^^^^^^^^^^^^^^^^^^^^
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\internals\managers.py", line 879, in reindex_indexer
    blk.take_nd(
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\internals\blocks.py", line 1015, in take_nd
    new_values = algos.take_nd(
                 ^^^^^^^^^^^^^^
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\array_algos\take.py", line 112, in take_nd
    return arr.take(indexer, fill_value=fill_value, allow_fill=allow_fill)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pandas\core\arrays\arrow\array.py", line 1651, in take
    return self._from_pyarrow_array(self._pa_array.take(indices))
                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "pyarrow/table.pxi", line 1083, in pyarrow.lib.ChunkedArray.take
    return _pc().take(self, indices)
  File "F:\ana\envs\nldm-v4\Lib\site-packages\pyarrow\compute.py", line 508, in take
    return call_function('take', [data, indices], options, memory_pool)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "pyarrow/_compute.pyx", line 610, in pyarrow._compute.call_function
    return func.call(args, options=options, memory_pool=memory_pool,
  File "pyarrow/_compute.pyx", line 405, in pyarrow._compute.Function.call
    result = GetResultValue(
  File "pyarrow/error.pxi", line 155, in pyarrow.lib.pyarrow_internal_check_status
    return check_status(status)
  File "pyarrow/error.pxi", line 92, in pyarrow.lib.check_status
    raise convert_status(status)
pyarrow.lib.ArrowMemoryError: malloc of size 982806400 failed
```

## `git status --short`

```text
?? experiments/plan_v4/m0/
```

## 備註

- 依手冊規則 5，未修改任何程式碼。
- 失敗發生於 `src/plan_v4_data.py:135`（`load_delay_rows` 讀入 parquet 後以 PyArrow 字串陣列過濾 `family` 時配置 ~937 MB 記憶體失敗）。當時系統尚餘約 8.37 GB 可用虛擬記憶體（commit limit 剩餘空間不足以同時容納完整載入與過濾複製）。
- 前置 S0 已通過（`tests/test_plan_v4_w1.py` + `tests/test_plan_v4_w2.py`：40 passed in 9.26s；原本 20 個 12/03 untracked 項目已備份移出至 `C:\Users\User\claude_project\untracked_backup_20261204`）。
