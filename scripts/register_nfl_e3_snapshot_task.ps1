# register_nfl_e3_snapshot_task.ps1 -- opt-in registration of ONLY ModelPrediction-NflE3Snapshot (research).
# Runs scripts\nfl_research\next_models_261218\e3_forward_scorer.py once a day in its default counts-only
# mode, so the per-game prediction snapshot (outputs\nfl_research\next_models_261218\e3_prediction_rows.csv)
# keeps every pre-kickoff NFL prediction even after the ledger archives retired rows. It never passes
# --read: the forward read is a one-time manual step (plan section 6 of
# docs\research\nfl_next_models_2026-12-18.md). It reads the ledger read-only and writes only under outputs\.
# Like ModelPrediction-CfbdSnapshot it is deliberately NOT a supervisor worker: a research job must never move
# the production health verdict.
#
# 06:30 local runs after the 06:00 settle task. The snapshot only needs pre-kickoff predictions, so the time is
# not load-bearing; StartWhenAvailable catches a missed day.
#
# Without -Enable this prints what it would do and changes nothing. With -Enable it registers or replaces this
# one task (-Force) and touches no other task. S4U needs an elevated shell; -LogonType Interactive works from a
# normal shell but runs only while the user is logged on (a missed day is caught up at the next logon).
#
# Usage (dry run):  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_nfl_e3_snapshot_task.ps1
#        (register): powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_nfl_e3_snapshot_task.ps1 -Enable
param(
    [switch]$Enable,
    [ValidateSet('Interactive', 'S4U')]
    [string]$LogonType = 'S4U',
    [string]$User = $env:USERNAME,
    [string]$At = '06:30'
)
$ErrorActionPreference = 'Stop'

$TaskName = 'ModelPrediction-NflE3Snapshot'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RuntimeRoot = if ($env:MODEL_PREDICTION_RUNTIME_ROOT) { $env:MODEL_PREDICTION_RUNTIME_ROOT.Trim() } else { '' }
$Py = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$Job = Join-Path $RepoRoot 'scripts\nfl_research\next_models_261218\e3_forward_scorer.py'
$vbs = Join-Path $RepoRoot 'scripts\run_silent.vbs'
# "exit $LASTEXITCODE": powershell -Command otherwise reports 0 after a failing native command.
$psArgs = "-WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command `"& { `$env:MODEL_PREDICTION_RUNTIME_ROOT = '$RuntimeRoot'; & '$Py' '$Job'; exit `$LASTEXITCODE }`""

if (-not $Enable) {
    Write-Output "task:      $TaskName"
    Write-Output "trigger:   daily at $At local"
    Write-Output "logon:     $LogonType as $User (priority 7 = BelowNormal, hidden, 30 minute limit, no overlapping runs)"
    Write-Output "action:    wscript.exe `"$vbs`" powershell.exe $psArgs"
    if (-not $RuntimeRoot) {
        Write-Output 'warning:   MODEL_PREDICTION_RUNTIME_ROOT is not set in this shell; -Enable would refuse until it is.'
    }
    Write-Output 'dry run: nothing changed; pass -Enable to register'
    exit 0
}

if (-not $RuntimeRoot) {
    throw 'MODEL_PREDICTION_RUNTIME_ROOT is not set; refusing to register a task without a runtime root. No task was changed.'
}
if ($LogonType -eq 'S4U' -and -not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'S4U registration needs an elevated (administrator) shell; pass -LogonType Interactive or elevate. No task was changed.'
}

$action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument "`"$vbs`" powershell.exe $psArgs" -WorkingDirectory $RepoRoot
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew -Hidden -Priority 7
$principal = New-ScheduledTaskPrincipal -UserId $User -LogonType $LogonType

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Force `
    -Description 'model-prediction NFL E3 forward scorer, counts only: keeps the per-game prediction snapshot current (research, never --read)' | Out-Null

$t = Get-ScheduledTask -TaskName $TaskName
Write-Output "registered: $TaskName (logon $($t.Principal.LogonType), user $($t.Principal.UserId), priority $($t.Settings.Priority), state $($t.State))"
Write-Output "trigger: daily at $At, start $($t.Triggers[0].StartBoundary)"
