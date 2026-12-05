# FAILED: S12 (`scripts/plan_v4_w2.py --only-l0`)

- **時間**：2026-12-05 21:10:50 ~ 21:11:28 (+08:00)，耗時 38 秒
- **分支 / Commit**：`plan-v4` @ `d5a9277`
- **主機環境**：`F:\ana\envs\nldm-v4\python.exe`（Windows 32 GB RAM；執行前 `FreePhysicalMemory` 7.53 GB / `FreeVirtualMemory` 8.43 GB；失敗後 `FreePhysicalMemory` 8.37 GB / `FreeVirtualMemory` 9.40 GB / `TotalVirtualMemorySize` 61.66 GB）
- **Exit code**：`1`

## 執行指令

```powershell
cmd /c "F:\ana\envs\nldm-v4\python.exe scripts\plan_v4_w2.py --only-l0 > experiments\plan_v4\m0\logs\S12_only_l0.log 2>&1"
```

## 完整錯誤訊息

```text
Traceback (most recent call last):
  File "C:\Users\User\claude_project\nldm-ann\scripts\plan_v4_w2.py", line 183, in <module>
    main()
  File "C:\Users\User\claude_project\nldm-ann\scripts\plan_v4_w2.py", line 103, in main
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
pyarrow.lib.ArrowMemoryError: realloc of size 1965612800 failed
```

## `git status --short`

```text
?? experiments/plan_v4/m0/logs/S12_only_l0.log
```

## 備註

- 依手冊規則 5 及 S12 失敗處理規範，未修改任何程式碼，亦未更新或 commit 任何 L0 清單。
- 前置檢查已通過：`git pull origin plan-v4` 已 fast-forward 至 `d5a9277`，`pytest tests/test_plan_v4_w1.py tests/test_plan_v4_w2.py -q` 全數通過（`44 passed in 13.29s`）。
- 失敗根因與先前 S1（`9712393`）相同：`src/plan_v4_data.py:135`（`load_delay_rows`）在完整載入 parquet 後以 PyArrow 字串陣列過濾 `family` 時，需重新配置約 1.83 GiB（`1965612800` bytes）記憶體失敗，主因是系統可用虛擬記憶體（Commit）僅約 8.43–9.40 GB。
- 當下主要記憶體佔用程序（Commit）：`msedge`（9.48 GB，33 個程序）、`PotPlayerMini64`（1.59 GB）、`Spotify`（1.52 GB）。
- 後續行動：請關閉上述高記憶體佔用程式，使系統可用虛擬記憶體（Commit）釋放至約 15–20 GB 後再重跑 S12。
