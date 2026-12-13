#Requires -Version 5.1
<#
  Installs/updates ML Lab from the folder this script lives in (the app copy, e.g. C:\mllab\app).
  Idempotent. Does not need administrator rights.

  - Python environment with uv (Python 3.12 + PyTorch CUDA wheels). Python itself is installed next to the app
    (default C:\mllab\python) and the environment holds real copies, not links into the installing user's profile,
    so the server can run under its own account without access to anyone's profile.
  - Data folder outside the user profile / OneDrive.
  - backend\.env created from .env.example on first run (never overwritten).
  - Frontend: uses frontend\dist if it was shipped prebuilt; otherwise builds it with npm.

  Usage:
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\install.ps1 [-DataDir C:\mllab\data] [-SupervisorStatus C:\ollama\supervisor\status.json]
#>
[CmdletBinding()]
param(
    [string]$DataDir = 'C:\mllab\data',
    [string]$SupervisorStatus = '',
    [string]$PythonDir = ''
)
$ErrorActionPreference = 'Stop'
$Root    = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Backend = Join-Path $Root 'backend'
$Front   = Join-Path $Root 'frontend'
$EnvFile = Join-Path $Backend '.env'
if (-not $PythonDir) { $PythonDir = Join-Path (Split-Path $Root -Parent) 'python' }

function Need($cmd, $hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "'$cmd' not found. $hint" }
}
Need 'uv' 'Install it with: winget install --id astral-sh.uv -e'

Write-Host "== data folder: $DataDir"
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

if (-not (Test-Path $EnvFile)) {
    Write-Host "== creating $EnvFile"
    $lines = @(
        'MLLAB_HOST=127.0.0.1',
        'MLLAB_PORT=8700',
        "MLLAB_DATA_DIR=$DataDir",
        '# Plain http over an SSH tunnel; switch to true once served over HTTPS (Tailscale Serve).',
        'MLLAB_COOKIE_SECURE=false'
    )
    if ($SupervisorStatus) { $lines += "MLLAB_SUPERVISOR_STATUS=$SupervisorStatus" }
    # UTF-8 without BOM (python-dotenv would read a BOM into the first key name).
    [IO.File]::WriteAllLines($EnvFile, $lines, (New-Object Text.UTF8Encoding $false))
} else {
    Write-Host "== keeping existing $EnvFile"
}

Write-Host "== python 3.12 (uv managed, in $PythonDir)"
$env:UV_PYTHON_INSTALL_DIR = $PythonDir
# uv hard-links from its cache by default; a hard link shares the cache file's permissions, which live in the
# installing user's profile. Copies inherit the app folder's permissions instead.
$env:UV_LINK_MODE = 'copy'
uv python install 3.12 | Out-Null
# uv exposes "cpython-3.12-..." as a junction; Windows refuses to traverse junctions from some logon types
# (SSH, S4U tasks: os error 448). Point uv at the concrete versioned folder instead.
$pyRoot = (uv python dir).Trim()
$pyDir = Get-ChildItem -LiteralPath $pyRoot -Directory |
    Where-Object { -not $_.LinkType -and $_.Name -match '^cpython-(3\.12\.\d+)-windows-x86_64-none$' } |
    Sort-Object { [version]($_.Name -replace '^cpython-(3\.12\.\d+)-.*$', '$1') } -Descending |
    Select-Object -First 1
if (-not $pyDir) { throw "no concrete Python 3.12 found in $pyRoot" }
$env:UV_PYTHON = Join-Path $pyDir.FullName 'python.exe'
Write-Host "   $env:UV_PYTHON"
# An environment built from a Python elsewhere (an older install) is rebuilt from this one.
$cfg = Join-Path $Backend '.venv\pyvenv.cfg'
if ((Test-Path $cfg) -and -not (Select-String -LiteralPath $cfg -SimpleMatch -Pattern "home = $PythonDir" -Quiet)) {
    Write-Host '   environment points to another Python: rebuilding it'
    Remove-Item -Recurse -Force (Join-Path $Backend '.venv')
}

Write-Host '== python environment (uv sync)'
Push-Location $Backend
try {
    uv sync --frozen --no-dev
    if ($LASTEXITCODE) { throw 'uv sync failed' }
    Write-Host '== GPU check'
    uv run --no-dev python -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, torch.cuda.get_device_name(0) if ok else '-'); x=torch.randn(256,256,device='cuda') if ok else None; print('matmul ok' if ok and (x@x).sum().isfinite() else 'no cuda')"
    Write-Host '== native modules (Smart App Control can block new unsigned binaries)'
    uv run --no-dev mllab doctor
    if ($LASTEXITCODE) { Write-Warning 'Some native modules are blocked: see the list above. The server still starts, but jobs that need them will fail.' }
} finally { Pop-Location }

if (Test-Path (Join-Path $Front 'dist\index.html')) {
    Write-Host '== frontend: using prebuilt dist'
} else {
    Need 'npm' 'Install Node.js LTS (winget install OpenJS.NodeJS.LTS) or ship frontend\dist prebuilt.'
    Write-Host '== frontend: npm ci + build'
    Push-Location $Front
    try { npm ci; npm run build } finally { Pop-Location }
}

Write-Host ''
Write-Host 'Done. Next steps:'
Write-Host "  1) Admin account:  cd $Backend; uv run mllab create-admin <user>"
Write-Host "  2) Autostart (as administrator):  scripts\windows\autostart.ps1"
