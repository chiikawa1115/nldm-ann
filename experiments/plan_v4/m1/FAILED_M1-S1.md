# FAILED_M1-S1

- **Date/Time**: 2026-12-06 22:15 (local)
- **Step**: `M1-S1` (Small-scale smoke test — LightGBM)
- **Preceding checks**:
  - `M1-S0`: PASS (`lightgbm==4.6.0`, `psutil==7.2.2`, `pytest` 63 passed in 190.15s)
  - `M1-S1` Ridge smoke: PASS (`exit=0`, 464s, `peak_rss=8.31GB` / 31.93 GB = 26.0%)

## Failed Command

```powershell
cmd /c "F:\ana\envs\nldm-v4\python.exe scripts\plan_v4_m1.py lgbm --types INV NAND2 AOI22 AO333 --seeds 11 --out-root experiments\plan_v4\m1_smoke > experiments\plan_v4\m1\logs\S1_smoke_lgbm.log 2>&1"
```

- **Exit code**: `-1073741818` (`0xC0000006`, Windows `STATUS_IN_PAGE_ERROR`)
- **Duration**: 1m17s
- **Failing log**: `experiments/plan_v4/m1/logs/S1_smoke_lgbm.log` (59 bytes):

```text
[cache] features_79ae211cec38_cd58daca32de rows=5,978,980 cols=68
```

No Python `Traceback` was emitted and no output files were created under `experiments/plan_v4/m1_smoke/lgbm/`.

## Root-Cause Diagnostics (Windows Event Log & Host State)

- **RAM / Disk at failure check**:
  - Total RAM: 31.93 GB (`FreeRAM_GB=15.65`, `FreeVirt_GB=19.65 / 61.66`)
  - Disk free space: `C: 33.13 GB`, `F: 300.84 GB`
- **Windows Application Error (2026-12-06 22:15:11)**:
  - `Windows cannot access the file ... Additional Data Error value: C000026E Disk type: 0`
  - `Faulting application name: python.exe ... Faulting module name: ntdll.dll ... Exception code: 0xc0000006 ... Faulting application path: F:\ana\envs\nldm-v4\python.exe`
- **Windows System Event Log (2026-12-06 22:01:52 – 22:16:01)**:
  - Repeated `disk` Event ID `153`: `The IO operation at logical block address ... for Disk 0 (PDO name: \Device\0000003d) was retried.`
  - `Disk 0` is `PLEXTOR PX-256M6S` (SATA, Partition 3 = `C:\`, 237.82 GB), which hosts the workspace/feature cache (`C:\Users\User\claude_project\nldm-ann\data\cache\plan_v4\`) and OS drive.
- Likely cause is a storage/I/O error on `Disk 0` (`C:`) triggering `STATUS_IN_PAGE_ERROR` (`0xC0000006`) during memory-mapped `.npy` cache reads or pagefile access.

## `git status --short` (before committing this failure report)

```text
?? experiments/plan_v4/m1/
?? experiments/plan_v4/m1_smoke/
```

Only `experiments/plan_v4/m1/FAILED_M1-S1.md` and `experiments/plan_v4/m1/logs/S1_smoke_lgbm.log` are committed per Runbook Rule 5; `experiments/plan_v4/m1_smoke/` is left untracked and uncommitted.
