#Requires -Version 5.1
#Requires -RunAsAdministrator
<#
  Runs ML Lab under its own Windows account without administrator rights, instead of the owner's account.

  If a bug in the lab ever let someone run code on this machine, that code would have this account's rights only:
  read the app, write the lab's data, logs and cache, and nothing in anyone's profile.

  What it does (idempotent):
    1. Creates the local account (default mllab-svc) with a random password nobody knows. Windows only lets an
       administrator register a task for another account with that account's password, so Task Scheduler keeps it
       (encrypted, by Windows); it is never shown or written anywhere else. The account may only log on as a batch
       job: no desktop, no network, no remote desktop.
    2. Permissions on the lab folder (default C:\mllab): administrators and the owner keep full control, the account
       reads the app and writes only data, logs and cache. Other accounts lose the write access they inherited from C:\.
    3. Lets the account leave its flags in the supervisor folder (files only; never its scripts in bin).
    4. Denies the account write access to top-level folders that any account could write (game launchers and
       similar), so it cannot change a program the owner runs later.
    5. Checks with a one-time task that the account can load PyTorch and see the GPU.
    6. Re-registers the 'MLLab' task under the account and checks that the server answers. If it does not, it puts
       the task back under the owner's account.

  Run it from an administrator terminal on the PC itself (not over SSH):
    powershell -ExecutionPolicy Bypass -File C:\mllab\app\scripts\windows\service-account.ps1
  Back to the owner's account:
    powershell -ExecutionPolicy Bypass -File C:\mllab\app\scripts\windows\service-account.ps1 -Undo
#>
[CmdletBinding()]
param(
    [string]$Account = 'mllab-svc',
    [string]$Root = 'C:\mllab',
    [string]$SupervisorDir = '',
    [switch]$Undo
)
$ErrorActionPreference = 'Stop'
$TaskName = 'MLLab'
$Backend  = Join-Path $Root 'app\backend'
$Exe      = Join-Path $Backend '.venv\Scripts\mllab.exe'
$Py       = Join-Path $Backend '.venv\Scripts\python.exe'
$Data     = Join-Path $Root 'data'
$Logs     = Join-Path $Root 'logs'
$Cache    = Join-Path $Root 'cache'
$Owner    = [Security.Principal.WindowsIdentity]::GetCurrent()

function Step($msg) { Write-Host "== $msg" -ForegroundColor Cyan }

# Can Everyone, Authenticated Users, Users or Interactive write here? (by SID: names change with the Windows language)
function Test-OpenToAll([string]$path) {
    try { $acl = Get-Acl -LiteralPath $path } catch { return $false }
    $rules = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
    [bool]($rules | Where-Object {
        $_.AccessControlType -eq 'Allow' -and ($_.FileSystemRights -band 0x116) -and
        $_.IdentityReference.Value -in 'S-1-1-0', 'S-1-5-11', 'S-1-5-32-545', 'S-1-5-4' })
}

# ---------------------------------------------------------------- the task
function New-LabAction([string]$exe, [string]$arguments, [string]$log) {
    # Caches and temp files go to the lab's own folder: the account has no use for a profile.
    $envs = @{ TEMP = "$Cache\tmp"; TMP = "$Cache\tmp"; TORCH_HOME = "$Cache\torch"; MPLCONFIGDIR = "$Cache\mpl"
               XDG_CACHE_HOME = $Cache; NUMBA_CACHE_DIR = "$Cache\numba"; PYTHONDONTWRITEBYTECODE = '1' }
    $sets = ($envs.GetEnumerator() | ForEach-Object { "set `"$($_.Key)=$($_.Value)`"" }) -join '& '
    New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\cmd.exe" -WorkingDirectory $Backend `
        -Argument "/c $sets& `"$exe`" $arguments >> `"$log`" 2>&1"
}

# With a password: the service account (Windows refuses S4U for another account). Without: the current user, S4U.
function Register-LabTask([string]$name, $action, [string]$userId, [string]$password, $settings, $trigger, [string]$description) {
    $common = @{ TaskName = $name; Force = $true; Action = $action }
    if ($settings) { $common.Settings = $settings }
    if ($trigger) { $common.Trigger = $trigger }
    if ($description) { $common.Description = $description }
    if ($password) {
        Register-ScheduledTask @common -User $userId -Password $password -RunLevel Limited | Out-Null
    } else {
        Register-ScheduledTask @common -Principal (New-ScheduledTaskPrincipal -UserId $userId -LogonType S4U -RunLevel Limited) | Out-Null
    }
}

function Register-Lab([string]$userId, [string]$password = '') {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='mllab.exe'" |
        Where-Object { $_.CommandLine -like '*mllab*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
        -StartWhenAvailable -MultipleInstances IgnoreNew
    $settings.Priority = 7  # below normal: the PC stays responsive for its owner
    Register-LabTask $TaskName (New-LabAction $Exe 'serve' "$Logs\server.log") $userId $password $settings `
        (New-ScheduledTaskTrigger -AtStartup) "ML Lab server (127.0.0.1:8700), as $userId"
    Start-ScheduledTask -TaskName $TaskName
}

function Wait-Health([int]$seconds = 120) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            if ((Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 'http://127.0.0.1:8700/api/health').Content -match '"ok":true') { return $true }
        } catch { }
        Start-Sleep 3
    }
    $false
}

if ($Undo) {
    Step "task '$TaskName' back under $($Owner.Name)"
    Register-Lab $Owner.Name
    if (Wait-Health) { Write-Host 'Server is up.' } else { Write-Warning "No answer yet. See $Logs\server.log" }
    return
}

if (-not (Test-Path -LiteralPath $Exe)) { throw "$Exe not found: run install.ps1 first" }
$home_ = (Get-Content (Join-Path $Backend '.venv\pyvenv.cfg') | Select-String '^home = (.*)$').Matches[0].Groups[1].Value
if (-not $home_.StartsWith($Root, [StringComparison]::OrdinalIgnoreCase)) {
    throw "The Python environment uses $home_, outside $Root. Run install.ps1 again (it installs Python in $Root\python)."
}
if (-not $SupervisorDir) {
    $line = Get-Content (Join-Path $Backend '.env') | Select-String '^MLLAB_SUPERVISOR_STATUS=(.+)$'
    if ($line) { $SupervisorDir = Split-Path $line.Matches[0].Groups[1].Value.Trim() -Parent }
}

# ---------------------------------------------------------------- 1. the account
Step "account $Account"
$bytes = New-Object byte[] 32
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
# Random, never shown: only Task Scheduler keeps it. The account cannot sign in interactively or over the network.
$plain = [Convert]::ToBase64String($bytes) + 'a1!'
$pw = ConvertTo-SecureString $plain -AsPlainText -Force
if (Get-LocalUser -Name $Account -ErrorAction SilentlyContinue) {
    Set-LocalUser -Name $Account -Password $pw
} else {
    New-LocalUser -Name $Account -Password $pw -PasswordNeverExpires -UserMayNotChangePassword `
        -Description 'Runs the ML Lab server. No administrator rights.' | Out-Null
}
$pw = $null
$sid = (Get-LocalUser -Name $Account).SID.Value
if ((Get-LocalGroupMember -SID 'S-1-5-32-544' | Where-Object { $_.SID.Value -eq $sid })) {
    throw "$Account is an administrator. Remove it from the Administrators group first."
}

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Security.Principal;
public static class LabRights {
    [StructLayout(LayoutKind.Sequential)] struct US { public ushort Length; public ushort MaximumLength; public IntPtr Buffer; }
    [StructLayout(LayoutKind.Sequential)] struct OA { public int Length; public IntPtr Root; public IntPtr Name; public int Attributes; public IntPtr Sd; public IntPtr Qos; }
    [DllImport("advapi32.dll")] static extern uint LsaOpenPolicy(IntPtr system, ref OA attrs, int access, out IntPtr handle);
    [DllImport("advapi32.dll")] static extern uint LsaAddAccountRights(IntPtr handle, byte[] sid, US[] rights, int count);
    [DllImport("advapi32.dll")] static extern uint LsaClose(IntPtr handle);
    [DllImport("advapi32.dll")] static extern int LsaNtStatusToWinError(uint status);
    public static void Grant(string sidText, string right) {
        var sid = new SecurityIdentifier(sidText);
        var bin = new byte[sid.BinaryLength];
        sid.GetBinaryForm(bin, 0);
        var oa = new OA();
        IntPtr h;
        uint s = LsaOpenPolicy(IntPtr.Zero, ref oa, 0x000F0FFF, out h);
        if (s != 0) throw new System.ComponentModel.Win32Exception(LsaNtStatusToWinError(s));
        var u = new US();
        u.Buffer = Marshal.StringToHGlobalUni(right);
        u.Length = (ushort)(right.Length * 2);
        u.MaximumLength = (ushort)(u.Length + 2);
        try {
            s = LsaAddAccountRights(h, bin, new US[] { u }, 1);
            if (s != 0) throw new System.ComponentModel.Win32Exception(LsaNtStatusToWinError(s));
        } finally { Marshal.FreeHGlobal(u.Buffer); LsaClose(h); }
    }
}
'@
foreach ($r in 'SeBatchLogonRight', 'SeDenyInteractiveLogonRight', 'SeDenyRemoteInteractiveLogonRight',
               'SeDenyNetworkLogonRight') {
    [LabRights]::Grant($sid, $r)
}
Write-Host "   batch logon only (no desktop, network or remote desktop sign-in)"

# ---------------------------------------------------------------- 2. the lab folder
Step "permissions on $Root"
icacls.exe $Root /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' `
    "*$($Owner.User.Value):(OI)(CI)M" "*${sid}:(OI)(CI)RX" | Out-Null
if ($LASTEXITCODE) { throw "icacls failed on $Root" }
Write-Host '   resetting the permissions below it (this takes a minute)'
icacls.exe (Join-Path $Root '*') /reset /T /C /Q | Out-Null
foreach ($d in $Data, $Logs, $Cache, "$Cache\tmp") {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
    icacls.exe $d /grant "*${sid}:(OI)(CI)M" | Out-Null
    if ($LASTEXITCODE) { throw "icacls failed on $d" }
}
Write-Host "   $Account reads the app and writes only data, logs and cache"

# ---------------------------------------------------------------- 3. supervisor flags
if ($SupervisorDir -and (Test-Path -LiteralPath $SupervisorDir)) {
    Step "supervisor folder $SupervisorDir"
    if (Test-OpenToAll $SupervisorDir) {
        Write-Warning "Any account can write to $SupervisorDir, including the scripts the supervisor runs as you. Run local-llm-node's state-acl.ps1 (or remove that access) before sharing."
    }
    # (OI)(NP): the files directly in this folder only. Without NP the rule would also reach the files inside
    # subfolders such as bin, which the supervisor runs as the owner.
    icacls.exe $SupervisorDir /remove:g "*$sid" | Out-Null
    icacls.exe $SupervisorDir /grant "*${sid}:(OI)(NP)M" | Out-Null
    if (Get-ChildItem -LiteralPath $SupervisorDir -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
            $_.DirectoryName -ne (Get-Item -LiteralPath $SupervisorDir).FullName -and
            ((Get-Acl -LiteralPath $_.FullName).GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]) |
                Where-Object { $_.IdentityReference.Value -eq $sid }) }) {
        throw "$Account still has access to files in a subfolder of $SupervisorDir"
    }
    Write-Host "   $Account can read the status and leave its flag files there"
}

# ---------------------------------------------------------------- 4. folders anyone could write
Step 'folders any account can write'
$skip = @('Windows', 'Program Files', 'Program Files (x86)', 'ProgramData', 'Users', '$Recycle.Bin',
          'System Volume Information', 'Recovery', 'Documents and Settings', 'PerfLogs', 'Config.Msi')
foreach ($drive in Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3') {
    $rootDir = "$($drive.DeviceID)\"
    icacls.exe $rootDir /deny "*${sid}:(AD,WD)" | Out-Null  # no new folders or files at the drive root
    foreach ($dir in Get-ChildItem -LiteralPath $rootDir -Directory -Force -ErrorAction SilentlyContinue) {
        if ($dir.FullName.TrimEnd('\') -ieq $Root.TrimEnd('\') -or ($rootDir -ieq 'C:\' -and $dir.Name -in $skip)) { continue }
        if (Test-OpenToAll $dir.FullName) {
            icacls.exe $dir.FullName /deny "*${sid}:(OI)(CI)(W,D,DC,WDAC,WO)" /C /Q | Out-Null
            Write-Host "   denied: $($dir.FullName)"
        }
    }
}

# ---------------------------------------------------------------- 5. can it use the GPU?
Step "checking that $Account can load PyTorch and use the GPU"
$checkLog = Join-Path $Logs 'service-account-check.log'
Remove-Item $checkLog -ErrorAction SilentlyContinue
$check = 'MLLab-AccountCheck'
$code = "import getpass, torch; ok = torch.cuda.is_available(); x = torch.randn(64, 64, device='cuda') if ok else None; " +
        "print('user', getpass.getuser(), 'torch', torch.__version__, 'cuda', ok, 'matmul', bool(ok and (x @ x).isfinite().all()))"
Register-LabTask $check (New-LabAction $Py "-c `"$code`"" $checkLog) "$env:COMPUTERNAME\$Account" $plain
try {
    Start-ScheduledTask -TaskName $check
    $deadline = (Get-Date).AddSeconds(180)
    do { Start-Sleep 2 } while ((Get-ScheduledTask -TaskName $check).State -eq 'Running' -and (Get-Date) -lt $deadline)
} finally {
    Unregister-ScheduledTask -TaskName $check -Confirm:$false
}
$out = if (Test-Path $checkLog) { Get-Content $checkLog -Raw } else { '' }
Write-Host "   $($out.Trim())"
if ($out -notmatch 'cuda True matmul True') {
    $plain = $null
    # A task from an earlier run still has the old password, which no longer works: hand it back to the owner.
    if ((Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue).Principal.UserId -like "*$Account") {
        Register-Lab $Owner.Name
    }
    throw "The account could not use the GPU (output above, also in $checkLog). Nothing else was changed in the task."
}

# ---------------------------------------------------------------- 6. switch the server
Step "task '$TaskName' under $Account"
Register-Lab "$env:COMPUTERNAME\$Account" $plain
$plain = $null
if (Wait-Health) {
    $proc = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*mllab*serve*' } |
        Select-Object -First 1
    $who = if ($proc) { (Invoke-CimMethod -InputObject $proc -MethodName GetOwner).User } else { '?' }
    Write-Host "Done. The server answers and runs as '$who'." -ForegroundColor Green
} else {
    Write-Warning "The server did not answer under $Account. Last lines of $Logs\server.log:"
    Get-Content "$Logs\server.log" -Tail 30 | Write-Host
    Write-Warning "Putting the task back under $($Owner.Name)."
    Register-Lab $Owner.Name
    if (Wait-Health) { Write-Host 'Server is up again under the owner account.' }
    exit 1
}
