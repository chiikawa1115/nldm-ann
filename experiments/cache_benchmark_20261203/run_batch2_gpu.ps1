# Windows PowerShell 5.1 — Batch 2 (GPU / CUDA GTX 1070 Run)
# Run only after verifying run_all_seed23.py GPU/RAM coordination status.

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
$LogFile = Join-Path $OutDir "batch2_gpu.log"

Remove-Item Env:\CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

function Write-Log {
    param([string]$Message)
    $Message | Tee-Object -FilePath $LogFile -Append
}

"=== Batch 2 GPU Run Started: $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') ===" | Set-Content -Path $LogFile -Encoding UTF8
Write-Log "RepoRoot=$RepoRoot"
Write-Log "CUDA_VISIBLE_DEVICES cleared (exists=$(Test-Path Env:\CUDA_VISIBLE_DEVICES))"

Write-Log ""
Write-Log "[Step 1/2] Running pytest on tests/test_cached_pipeline.py (CPU + CUDA paths)..."
& $Python -m pytest tests/test_cached_pipeline.py -v 2>&1 | Tee-Object -FilePath $LogFile -Append
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Log "[FAILED] pytest exited with code $code"
    exit $code
}

Write-Log ""
Write-Log "[Step 2/2] Running src/benchmark_pipeline.py..."
& $Python src/benchmark_pipeline.py `
    --cache-dir data/cache/asap7_nldm_f32 `
    --parquet data/processed/asap7_nldm.parquet `
    --manifest experiments/asap7_generalization_v1/manifests/unseen_cell_seed23.json `
    --baseline-run-dir experiments/asap7_generalization_v1/runs/unseen_cell_seed23_modelseed23 `
    --baseline-metadata experiments/global_ann_ridge_metadata/unseen_cell_seed23_modelseed23.json `
    --out-dir experiments/cache_benchmark_20261203 2>&1 | Tee-Object -FilePath $LogFile -Append
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Log "[FAILED] src/benchmark_pipeline.py exited with code $code"
    exit $code
}

Write-Log ""
Write-Log "=== Batch 2 GPU Run Completed Successfully: $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') ==="
exit 0
