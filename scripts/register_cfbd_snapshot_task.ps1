# register_cfbd_snapshot_task.ps1 -- opt-in registration of ONLY ModelPrediction-CfbdSnapshot (research).
# The weekly job runs scripts\cfbd_snapshot_priors.py directly, through the project's silent launcher
# (scripts\run_silent.vbs). It is deliberately NOT a supervisor worker: system_health would degrade on
# a worker that never ran, and a research job must never move the production health verdict. The script's
# own lock file stops concurrent runs, and each run leaves a status file and an exit code (see
# docs\operations\cfbd_snapshots.md).
#
# Without -Enable this prints what it would do and changes nothing: no task is read, created or replaced.
# With -Enable it registers or replaces this one task in a single call (-Force), so a failed registration
# never leaves a half state. It touches no other task, and it never runs the task: the operator triggers
# the first run on purpose and checks the status output.
#
# The action carries the runtime root only. It must never carry the API key, because the action text is
# stored in plain text in the task definition. The job reads the key from the API key variable in the task
# user's environment; whether an S4U task sees a user environment variable is not verified, so the first
# triggered run is the test.
#
# Usage (dry run):  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_cfbd_snapshot_task.ps1
#        (register): powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_cfbd_snapshot_task.ps1 -Enable
param(
    [switch]$Enable,
    [ValidateSet('Interactive', 'S4U')]
    [string]$LogonType = 'S4U',
    [string]$User = $env:USERNAME,
    [ValidateSet('Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday')]
    [string]$DayOfWeek = 'Wednesday',
    [string]$At = '05:40'
)
$ErrorActionPreference = 'Stop'

$TaskName = 'ModelPrediction-CfbdSnapshot'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RuntimeRoot = if ($env:MODEL_PREDICTION_RUNTIME_ROOT) { $env:MODEL_PREDICTION_RUNTIME_ROOT.Trim() } else { '' }
$Py = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$Job = Join-Path $RepoRoot 'scripts\cfbd_snapshot_priors.py'
$vbs = Join-Path $RepoRoot 'scripts\run_silent.vbs'
# The final "exit $LASTEXITCODE" matters: powershell -Command otherwise reports 0 after a failing native
# command, so Task Scheduler would show every stopped or failed run as a success.
$psArgs = "-WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command `"& { `$env:MODEL_PREDICTION_RUNTIME_ROOT = '$RuntimeRoot'; & '$Py' '$Job' run; exit `$LASTEXITCODE }`""

if (-not $Enable) {
    Write-Output "task:      $TaskName"
    Write-Output "trigger:   weekly, $DayOfWeek at $At local"
    Write-Output "logon:     $LogonType as $User (priority 7 = BelowNormal, hidden, 1 hour limit, no overlapping runs)"
    Write-Output "action:    wscript.exe `"$vbs`" powershell.exe $psArgs"
    if (-not $RuntimeRoot) {
        Write-Output 'warning:   MODEL_PREDICTION_RUNTIME_ROOT is not set in this shell; -Enable would refuse until it is.'
    }
    Write-Output 'dry run: nothing changed; pass -Enable to register'
    exit 0
}

if (-not $RuntimeRoot) {
    throw 'MODEL_PREDICTION_RUNTIME_ROOT is not set; refusing to register a task that would fall back to a repo-local runtime. No task was changed.'
}
if ($LogonType -eq 'S4U' -and -not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'S4U registration needs an elevated (administrator) shell; no task was changed.'
}

$action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument "`"$vbs`" powershell.exe $psArgs" -WorkingDirectory $RepoRoot
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $DayOfWeek -At $At
# Priority 7 = BelowNormal, as the other model-prediction tasks. StartWhenAvailable catches a missed week.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew -Hidden -Priority 7
$principal = New-ScheduledTaskPrincipal -UserId $User -LogonType $LogonType

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Force `
    -Description 'model-prediction weekly CFBD as-published preseason snapshot (research only, own call budget and lock)' | Out-Null

$t = Get-ScheduledTask -TaskName $TaskName
Write-Output "registered: $TaskName (logon $($t.Principal.LogonType), user $($t.Principal.UserId), priority $($t.Settings.Priority), state $($t.State))"
Write-Output "trigger: weekly $DayOfWeek at $At, start $($t.Triggers[0].StartBoundary)"
Write-Output 'not started: trigger one run on purpose from Task Scheduler, then run: python scripts\cfbd_snapshot_priors.py status'
