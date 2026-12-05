<#
    One-command local run for Signary (Windows / PowerShell).

    - creates the virtual environment if missing
    - installs backend dependencies
    - builds the frontend if its artefacts are absent or stale
    - starts the API, which also serves the built SPA

    Usage:  .\scripts\run.ps1            (default port 8000)
            .\scripts\run.ps1 -Port 8100
            .\scripts\run.ps1 -Rebuild   (force a frontend rebuild)
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$Rebuild,
    [switch]$SkipInstall
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root '.venv'
$python = Join-Path $venv 'Scripts\python.exe'

function Write-Step($message) { Write-Host "==> $message" -ForegroundColor Cyan }

if (-not (Test-Path $python)) {
    Write-Step 'Creating virtual environment'
    python -m venv $venv
    if (-not (Test-Path $python)) { throw "venv creation failed; is 'python' on PATH?" }
}

if (-not $SkipInstall) {
    Write-Step 'Installing backend dependencies'
    & $python -m pip install --disable-pip-version-check -q -r (Join-Path $root 'backend\requirements.txt')
}

$dist = Join-Path $root 'backend\frontend_dist\index.html'
$frontend = Join-Path $root 'frontend'
if ($Rebuild -or -not (Test-Path $dist)) {
    if (-not (Test-Path (Join-Path $frontend 'node_modules'))) {
        Write-Step 'Installing frontend dependencies'
        Push-Location $frontend; npm install --no-audit --no-fund; Pop-Location
    }
    Write-Step 'Building frontend'
    Push-Location $frontend; npm run build; Pop-Location
    if (-not (Test-Path $dist)) { throw 'frontend build did not produce backend/frontend_dist/index.html' }
} else {
    Write-Step 'Using existing frontend build (pass -Rebuild to refresh)'
}

if (-not (Test-Path (Join-Path $root 'backend\models\mediapipe\hand_landmarker.task'))) {
    Write-Warning 'hand_landmarker.task is missing; hand detection will fail. See docs/DEPLOYMENT.md.'
}

Write-Step "Starting Signary on http://localhost:$Port  (landing: /  ·  app: /app  ·  api docs: /api/docs)"
Push-Location (Join-Path $root 'backend')
try {
    & $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
