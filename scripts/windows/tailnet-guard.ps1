#Requires -Version 5.1
#Requires -RunAsAdministrator
<#
  A second barrier for a machine shared over Tailscale.

  On Windows, Tailscale adds a firewall rule (Tailscale-In) that accepts every inbound connection on its interface,
  so the tailnet policy is the only thing between a guest and every port on this PC (file sharing, SSH, Ollama...).
  This script adds two block rules that win over that allow rule: devices on the tailnet that are not yours can only
  reach TCP 443, which is Tailscale Serve in front of ML Lab. Your own devices (same Tailscale user as this machine)
  keep full access. The local network is not affected.

  Re-run it after adding a device to your tailnet, so the new device counts as yours.

  Usage (administrator terminal):
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\tailnet-guard.ps1 [-AllowAddress 100.a.b.c] [-WhatIf]
    powershell -ExecutionPolicy Bypass -File .\scripts\windows\tailnet-guard.ps1 -Remove

  -RevertAfterSeconds N  removes the rules again after N seconds unless the script is run with -Keep before then.
                         For applying it remotely: if the new rules cut your own connection, they undo themselves.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string[]]$AllowAddress = @(),
    [switch]$Remove,
    [int]$RevertAfterSeconds = 0,
    [switch]$Keep
)
$ErrorActionPreference = 'Stop'
$Group = 'ML Lab tailnet guard'
$Flag = Join-Path $env:ProgramData 'mllab-tailnet-guard.keep'

if ($Keep) { New-Item -ItemType File -Force -Path $Flag | Out-Null; Write-Host 'Rules kept.'; return }

Get-NetFirewallRule -Group $Group -ErrorAction SilentlyContinue | Remove-NetFirewallRule
if ($Remove) { Write-Host 'Tailnet guard removed.'; return }

$ts = Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe'
$st = & $ts status --json | ConvertFrom-Json
if (-not $st.Self) { throw 'tailscale status gave no data; is Tailscale running?' }
$self = @($st.Self.TailscaleIPs)
$own = @($AllowAddress)
foreach ($p in $st.Peer.PSObject.Properties) {
    if ($p.Value.UserID -eq $st.Self.UserID) { $own += @($p.Value.TailscaleIPs) }
}
$own = $own | Where-Object { $_ } | Sort-Object -Unique

# ---------------------------------------------------------------- address ranges outside your own devices
function ToInt([string]$ip) {
    $b = [Net.IPAddress]::Parse($ip).GetAddressBytes()
    [Array]::Reverse($b)
    [Numerics.BigInteger]::new([byte[]]($b + 0))
}
function ToIp([Numerics.BigInteger]$n, [int]$len) {
    $b = $n.ToByteArray()
    $b = [byte[]]($b + (,0 * 17))[0..($len - 1)]
    [Array]::Reverse($b)
    ([Net.IPAddress]::new($b)).ToString()
}
function Complement([string]$first, [string]$last, [string[]]$holes, [int]$len) {
    $lo = ToInt $first; $hi = ToInt $last
    $ranges = @()
    $cur = $lo
    foreach ($h in ($holes | ForEach-Object { ToInt $_ } | Where-Object { $_ -ge $lo -and $_ -le $hi } | Sort-Object)) {
        if ($h -gt $cur) { $ranges += '{0}-{1}' -f (ToIp $cur $len), (ToIp ($h - 1) $len) }
        $cur = $h + 1
    }
    if ($cur -le $hi) { $ranges += '{0}-{1}' -f (ToIp $cur $len), (ToIp $hi $len) }
    $ranges
}
$v4 = @($own | Where-Object { $_ -notmatch ':' })
$v6 = @($own | Where-Object { $_ -match ':' })
$remote = @(Complement '100.64.0.0' '100.127.255.255' $v4 4) +
          @(Complement 'fd7a:115c:a1e0::' 'fd7a:115c:a1e0:ffff:ffff:ffff:ffff:ffff' $v6 16)

Write-Host "This machine: $($self -join ', ')"
Write-Host "Your devices (full access): $(($own | Where-Object { $_ -notin $self }) -join ', ')"
Write-Host "Everyone else on the tailnet: TCP 443 only"
Write-Verbose "Blocked sources: $($remote -join ', ')"

if ($PSCmdlet.ShouldProcess('Windows Firewall', "Block tailnet traffic to $($self -join ', ') except TCP 443")) {
    $common = @{ Group = $Group; Direction = 'Inbound'; Action = 'Block'; Profile = 'Any'
                 LocalAddress = $self; RemoteAddress = $remote }
    New-NetFirewallRule @common -Name 'MLLab-TailnetGuard-TCP' -DisplayName 'ML Lab tailnet guard (TCP except 443)' `
        -Protocol TCP -LocalPort @('1-442', '444-65535') | Out-Null
    New-NetFirewallRule @common -Name 'MLLab-TailnetGuard-UDP' -DisplayName 'ML Lab tailnet guard (UDP)' `
        -Protocol UDP | Out-Null
    Write-Host 'Tailnet guard on.'

    if ($RevertAfterSeconds -gt 0) {
        Remove-Item -Force $Flag -ErrorAction SilentlyContinue
        # Started through WMI so it outlives the remote session that ran this script. Not a scheduled task.
        $undo = "Start-Sleep $RevertAfterSeconds; if (-not (Test-Path '$Flag')) { " +
                "Get-NetFirewallRule -Group '$Group' | Remove-NetFirewallRule }"
        $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($undo))
        Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
            CommandLine = "powershell.exe -NoProfile -WindowStyle Hidden -EncodedCommand $enc" } | Out-Null
        Write-Host "The rules undo themselves in $RevertAfterSeconds s unless you run this script with -Keep."
    }
}
