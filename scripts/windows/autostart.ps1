#Requires -Version 5.1
#Requires -RunAsAdministrator
<#
  Registers the scheduled task 'MLLab' that starts the server at boot (no login needed) and restarts it on
  failure. Runs as the current user with LogonType S4U (no password stored). Idempotent.
  The server only listens on 127.0.0.1: nothing is exposed to the network by this script.

  Usage (administrator terminal):
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\autostart.ps1 [-WhatIf]
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\autostart.ps1 -Remove
#>
[CmdletBinding(SupportsShouldProcess)]
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$TaskName = 'MLLab'
$Root     = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Backend  = Join-Path $Root 'backend'
$Uv       = (Get-Command uv -ErrorAction Stop).Source
$LogDir   = 'C:\mllab\logs'

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing -and $PSCmdlet.ShouldProcess($TaskName, 'Stop and remove task')) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}
if ($Remove) { Write-Host "Task $TaskName removed."; return }

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
# cmd wrapper so stdout/stderr land in a log file.
$cmdLine = "/c `"`"$Uv`" run --no-dev mllab serve >> `"$LogDir\server.log`" 2>&1`""
$action    = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\cmd.exe" -Argument $cmdLine -WorkingDirectory $Backend
$trigger   = New-ScheduledTaskTrigger -AtStartup
# Real identity of this process: over SSH $env:USERDOMAIN can be "WORKGROUP", which does not resolve to a SID.
$user      = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
$settings  = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -StartWhenAvailable -MultipleInstances IgnoreNew
# Below-normal CPU priority: the PC stays responsive for its owner while jobs run.
$settings.Priority = 7

if ($PSCmdlet.ShouldProcess($TaskName, "Register (runs '$Uv run mllab serve' in $Backend)")) {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal `
        -Settings $settings -Description 'ML Lab server (127.0.0.1:8700)' | Out-Null
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Task $TaskName registered and started. Log: $LogDir\server.log"
}
