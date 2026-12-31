# Copies the call logs from the machine the agent runs on to this Windows PC: logs/turns (step-by-step timing of every
# reply) and logs/conversations (transcript and audio). Only new or changed files are copied; nothing is deleted on
# either side. The files hold what customers said: keep them out of git (logs/ is ignored here).
#
#   .\pull_logs.ps1 -Vm user@host -Once       one check
#   .\pull_logs.ps1 -Vm user@host             a check every 20 seconds until stopped
#   .\pull_logs.ps1 -Vm user@host -Install    the same in the background, from every logon (a scheduled task)
#
# ssh must reach the machine with a key, without asking for a password. <Dest>/last-update.txt says how the latest check
# went. To remove the task: Unregister-ScheduledTask -TaskName 'Real-estate call logs' (a copy already running goes on
# until logoff).
param(
    [Parameter(Mandatory)][string]$Vm,
    [string]$Remote = 'Projects/re-agent/realestate-agent/logs',   # on the VM, from the home directory
    [string]$Dest = (Join-Path (Split-Path $PSScriptRoot) 'logs'),
    [string]$TaskName = 'Real-estate call logs',
    [switch]$Once,
    [switch]$Install
)
New-Item -ItemType Directory -Force $Dest | Out-Null
$Dest = (Resolve-Path -LiteralPath $Dest).Path

if ($Install) {
    $run = "--headless powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Vm `"$Vm`" -Remote `"$Remote`" -Dest `"$Dest`""
    $me = "$env:USERDOMAIN\$env:USERNAME"
    $task = @{
        TaskName  = $TaskName
        Action    = New-ScheduledTaskAction -Execute 'conhost.exe' -Argument $run
        Trigger   = New-ScheduledTaskTrigger -AtLogOn -User $me
        Principal = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
        Settings  = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
    }
    Register-ScheduledTask @task -Description 'Copies new real-estate agent call logs to this PC' -ErrorAction Stop | Out-Null
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Task '$TaskName' copies the logs to $Dest from now on."
    exit 0
}

$ssh = '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=10'
while ($true) {
    $new = 0; $failed = $false
    foreach ($part in 'turns', 'conversations') {
        $folder = Join-Path $Dest $part
        New-Item -ItemType Directory -Force $folder | Out-Null
        $list = ssh @ssh $Vm "find $Remote/$part -maxdepth 1 -type f -printf '%s %f\n'"
        if ($LASTEXITCODE -ne 0) { $failed = $true; break }
        $want = @(foreach ($line in $list) {
            $size, $name = $line -split ' ', 2
            $have = Get-Item -LiteralPath (Join-Path $folder $name) -ErrorAction SilentlyContinue
            if (-not $have -or $have.Length -ne [long]$size) { $name }
        })
        for ($i = 0; $i -lt $want.Count; $i += 20) {
            $files = @($want[$i..([Math]::Min($i + 19, $want.Count - 1))] | ForEach-Object { "${Vm}:$Remote/$part/$_" })
            scp -q -p @ssh $files $folder
            if ($LASTEXITCODE -ne 0) { $failed = $true }
        }
        $new += $want.Count
    }
    if ($failed) { $say = 'could not copy everything; is the machine reachable?' }
    elseif ($new) { $say = "$new new or updated file(s)" }
    else { $say = 'up to date' }
    $say = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $say"
    Set-Content -LiteralPath (Join-Path $Dest 'last-update.txt') $say -ErrorAction SilentlyContinue
    if ($Once) { Write-Host $say; exit [int]$failed }
    Start-Sleep -Seconds 20
}
