param(
    [switch]$DownloadWeights,
    [switch]$CpuOnly,
    [string]$CudaTag = "cu126",
    [string]$PythonVersion = "3.12"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Resolve-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $localUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $localUv) { return $localUv }
    Write-Host "[1/6] Installing uv package manager..." -ForegroundColor Cyan
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    if (Test-Path $localUv) { return $localUv }
    throw "uv installation did not produce $localUv. Please install uv manually: https://docs.astral.sh/uv/"
}

$UvExe = Resolve-Uv
Write-Host "[2/6] Using uv: $UvExe" -ForegroundColor Green

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[3/6] Creating Python $PythonVersion virtual environment (.venv)..." -ForegroundColor Cyan
    & $UvExe venv .venv --python $PythonVersion
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[3/6] Existing .venv found, reusing." -ForegroundColor Green
}

$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

Write-Host "[4/6] Installing nnunetv2 (editable) + TotalSegmentator + local 3D dependencies..." -ForegroundColor Cyan
& $UvExe pip install --python $PyExe -e . -r requirements-local-3d.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$HasGpu = $false
if (-not $CpuOnly) {
    $nv = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nv) {
        & $nv.Source --query-gpu=name --format=csv,noheader *> $null
        if ($LASTEXITCODE -eq 0) { $HasGpu = $true }
    }
}

if ($HasGpu) {
    Write-Host "[5/6] NVIDIA GPU detected -> installing CUDA ($CudaTag) PyTorch & torchvision..." -ForegroundColor Cyan
    & $UvExe pip install --python $PyExe --no-deps --reinstall torch torchvision --index-url "https://download.pytorch.org/whl/$CudaTag"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[5/6] Running in CPU mode (skipping CUDA PyTorch download)." -ForegroundColor Yellow
}

if ($DownloadWeights) {
    Write-Host "[6/6] Pre-downloading TotalSegmentator open CT weights (total_fast + liver_combo)..." -ForegroundColor Cyan
    & $PyExe -c "from liver3d.models import ensure_totalseg_weights; ensure_totalseg_weights('total_fast'); ensure_totalseg_weights('liver_combo')"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[6/6] Skipping weight pre-download (weights auto-download on first CT run or from Web UI)." -ForegroundColor Gray
}

Write-Host "`n=== Verifying local installation ===" -ForegroundColor Green
& $PyExe -c "import torch, nnunetv2, totalsegmentator; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PyExe -m pytest tests tests_local -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nSetup complete! Launch Web UI anytime via Start-Local-3D.cmd." -ForegroundColor Green
