# register_git_sync_task.ps1 -- register ONLY ModelPrediction-GitSync (operator ask 2026-12-11).
# Nightly at 23:30 local it runs scripts/daily_git_sync.ps1: commit the live working tree, push, open a
# PR into main and merge it. 23:30 sits clear of the hourly daily runs (:02, about 5 minutes each), the
# 00:30 daily, the 01:00 settle and the 03:00 backup.
#
# Logon type is Interactive on purpose, unlike the S4U worker tasks: git and gh read their GitHub
# credentials from Windows Credential Manager, which an S4U logon (no password, no user key) cannot open.
# The cost is that the task runs only while the user is logged on; -StartWhenAvailable runs a missed night
# at the next logon. Interactive registration needs no elevated shell. Touches no other task.
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_git_sync_task.ps1 [-At 23:30]
param(
    [string]$At = '23:30',
    [string]$RuntimeRoot = 'E:\model-prediction-runtime'
)
$ErrorActionPreference = 'Stop'
$TaskName = 'ModelPrediction-GitSync'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$vbs = Join-Path $RepoRoot 'scripts\run_silent.vbs'
$script = Join-Path $RepoRoot 'scripts\daily_git_sync.ps1'

$action = New-ScheduledTaskAction -Execute 'wscript.exe' `
    -Argument "`"$vbs`" powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -File `"$script`" -RuntimeRoot `"$RuntimeRoot`"" `
    -WorkingDirectory $RepoRoot
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew -Hidden -Priority 7
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Force `
    -Description 'model-prediction nightly git sync: commit, push, PR into main, merge (scripts/daily_git_sync.ps1)' | Out-Null

$t = Get-ScheduledTask -TaskName $TaskName
Write-Output "registered: $TaskName (logon $($t.Principal.LogonType), user $($t.Principal.UserId), state $($t.State))"
Write-Output "trigger: daily at $At; log and last_run.json under $RuntimeRoot\logs\git_sync"
