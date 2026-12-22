# Registers the two scheduled passes of the pure-model forward test (run_forward.py).
# NOT RUN. Run it only after the person approves scheduling, the dry run's tip pass is well inside its limit,
# and `run_forward.py start` has opened the test. Needs an elevated shell (S4U), like the other worker tasks.
# It adds its own two tasks and replaces nothing else.
# Health, read-only, for an alert (exit 1 and one line when something is wrong):
#   $env:MODEL_PREDICTION_RUNTIME_ROOT='E:\model-prediction-runtime'; & 'E:\model-prediction-runtime\research\nba_pure_forward\venv\Scripts\python.exe' -I -B <snapshot>\scripts\nba_research\pure_prob_forward\run_forward.py check --heads E:\MP\outputs\nba\pure_prob_forward\chain_heads.csv
[CmdletBinding()]
param(
    # The frozen copy of the code the test runs from, never the working tree.
    [string]$SnapshotRoot = 'E:\model-prediction-runtime\research\nba_pure_forward\snapshot',
    # In the working tree, so the nightly git sync takes the chain heads off the runtime root.
    [string]$HeadsFile = 'E:\MP\outputs\nba\pure_prob_forward\chain_heads.csv',
    [string]$RuntimeRoot = 'E:\model-prediction-runtime',
    # The test's own venv: every pass refuses any other python.
    [string]$Py = 'E:\model-prediction-runtime\research\nba_pure_forward\venv\Scripts\python.exe',
    [string]$User = "$env:USERDOMAIN\$env:USERNAME"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath (Join-Path $SnapshotRoot 'scripts\nba_research\pure_prob_forward\run_forward.py'))) {
    throw "no frozen copy at $SnapshotRoot"
}

$vbs = Join-Path $SnapshotRoot 'scripts\run_silent.vbs'
if (-not (Test-Path -LiteralPath $vbs)) { throw "no run_silent.vbs at $vbs" }
if (-not (Test-Path -LiteralPath $Py)) { throw "no python at $Py" }
$script = Join-Path $SnapshotRoot 'scripts\nba_research\pure_prob_forward\run_forward.py'

function Register-ForwardTask([string]$TaskName, [string]$Pass, $Triggers, [timespan]$Limit, [string]$Description) {
    # The pass sets one BLAS thread and below-normal priority itself; task priority 7 is below normal too.
    # IgnoreNew plus the pass's own lock stop passes overlapping. It takes no lock the daily run takes.
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Hidden `
        -StartWhenAvailable -MultipleInstances IgnoreNew -Priority 7 -ExecutionTimeLimit $Limit
    $psArgs = "-WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command `"& { `$env:MODEL_PREDICTION_RUNTIME_ROOT = '$RuntimeRoot'; `$env:OPENBLAS_NUM_THREADS = '1'; & '$Py' -I -B '$script' $Pass --heads '$HeadsFile'; exit `$LASTEXITCODE }`""
    $action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument "`"$vbs`" powershell.exe $psArgs" -WorkingDirectory $SnapshotRoot
    $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType S4U
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $Triggers -Settings $settings `
        -Principal $principal -Description $Description | Out-Null
    Write-Output "registered: $TaskName"
}

# Machine time (ET), clear of the 00:30 run and between the daily run's hourly :02 starts. The later times retry a
# morning whose earlier games or boxes were late; a finished morning is not rebuilt.
$morning = @('10:12', '11:12', '12:12', '14:12') | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
Register-ForwardTask 'ModelPrediction-PureForwardMorning' 'morning' $morning (New-TimeSpan -Minutes 45) `
    'nba-pure forward test: build the day history (research, no bets)'

# Every 10 minutes 10:27 to 23:57: games are saved 5 to 60 minutes before tip; nothing runs near 00:30.
$tip = New-ScheduledTaskTrigger -Daily -At '10:27'
$tip.Repetition = (New-ScheduledTaskTrigger -Once -At '10:27' -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Hours 13 -Minutes 31)).Repetition
Register-ForwardTask 'ModelPrediction-PureForwardTip' 'tip' $tip (New-TimeSpan -Minutes 20) `
    'nba-pure forward test: save forecasts before tip (research, no bets)'
