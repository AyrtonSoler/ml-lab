#Requires -Version 5.1
<#
  Called by scripts/mac/deploy.sh after the package is unpacked into a staging folder.
  Replaces the app code in -Target while keeping backend\.env and backend\.venv, runs install.ps1 and
  restarts the 'MLLab' task if it exists.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Target,
    [string]$SupervisorStatus = ''
)
$ErrorActionPreference = 'Stop'
$Staging = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if ($Staging -eq (Resolve-Path -LiteralPath $Target -ErrorAction SilentlyContinue).Path) { throw 'staging == target' }

$task = Get-ScheduledTask -TaskName 'MLLab' -ErrorAction SilentlyContinue
if ($task) {
    Stop-ScheduledTask -TaskName 'MLLab'
    # The task runs cmd -> mllab.exe (or uv) -> python; stop the server and its job processes.
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='mllab.exe'" |
        Where-Object { $_.CommandLine -like '*mllab*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

New-Item -ItemType Directory -Force -Path $Target | Out-Null
$keep = @('.env', '.venv')
Get-ChildItem -LiteralPath $Target -Force | Where-Object { $_.Name -ne 'backend' } | Remove-Item -Recurse -Force
$tb = Join-Path $Target 'backend'
if (Test-Path $tb) { Get-ChildItem -LiteralPath $tb -Force | Where-Object { $_.Name -notin $keep } | Remove-Item -Recurse -Force }
Copy-Item -Path (Join-Path $Staging '*') -Destination $Target -Recurse -Force

$install = Join-Path $Target 'scripts\windows\install.ps1'
if ($SupervisorStatus) { & $install -SupervisorStatus $SupervisorStatus } else { & $install }

if ($task) { Start-ScheduledTask -TaskName 'MLLab'; Write-Host 'MLLab task restarted.' }
else { Write-Host 'MLLab task not installed yet (run scripts\windows\autostart.ps1 as administrator).' }
