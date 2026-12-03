# Windows PowerShell 5.1 — Batch 1 (Pure CPU Isolation)
# Zero GPU touch while background run_all_seed23.py runs.

$ErrorActionPreference = "Continue"

$RepoRoot = if ($PSScriptRoot) {
    Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
} else {
    "C:\Users\User\claude_project\nldm-ann"
}
Set-Location $RepoRoot

$Python = "F:\ana\envs\nldm-v4\python.exe"
$OutDir = Join-Path $RepoRoot "experiments\cache_benchmark_20261203"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$LogFile = Join-Path $OutDir "batch1_cpu.log"

$env:CUDA_VISIBLE_DEVICES = ""

function Write-Log {
    param([string]$Message)
    $Message | Tee-Object -FilePath $LogFile -Append
}

"=== Batch 1 CPU Run Started: $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') ===" | Set-Content -Path $LogFile -Encoding UTF8
Write-Log "RepoRoot=$RepoRoot"
Write-Log "CUDA_VISIBLE_DEVICES='$env:CUDA_VISIBLE_DEVICES'"

Write-Log ""
Write-Log "[Step 1/2] Running pytest (tests/test_cached_pipeline.py, tests/test_global_engine.py, tests/test_generalization.py)..."
& $Python -m pytest tests/test_cached_pipeline.py tests/test_global_engine.py tests/test_generalization.py -v 2>&1 | Tee-Object -FilePath $LogFile -Append
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Log "[FAILED] pytest exited with code $code"
    exit $code
}

Write-Log ""
Write-Log "[Step 2/2] Running src/feature_cache.py all (cpu-profile + build-cache + verify-cache)..."
& $Python src/feature_cache.py all `
    --parquet data/processed/asap7_nldm.parquet `
    --manifest experiments/asap7_generalization_v1/manifests/unseen_cell_seed23.json `
    --cache-dir data/cache/asap7_nldm_f32 `
    --out-dir experiments/cache_benchmark_20261203 `
    --background-active false 2>&1 | Tee-Object -FilePath $LogFile -Append
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Log "[FAILED] src/feature_cache.py all exited with code $code"
    exit $code
}

Write-Log ""
Write-Log "=== Batch 1 CPU Run Completed Successfully: $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') ==="
exit 0
