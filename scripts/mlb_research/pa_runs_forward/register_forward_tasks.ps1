# register_forward_tasks.ps1 -- the three scheduled tasks of the MLB 2027 new-games test.
#
# NOT RUN. Plan section 6 step 9: run on 2027-03-24, in an elevated shell, after the frozen snapshot and its
# environment exist and `run_forward.py start` has written the chain. The command string goes through
# run_silent.vbs as in scripts/register_windows_tasks.ps1; it was tried by hand, never from Task Scheduler.
#
#   MlbPaForward-Morning   daily 09:01          the morning run (the runner retries by itself until 09:45)
#   MlbPaForward-Health    daily 10:35          adds to ALERT.txt and exits 1 when something needs a person
#   MlbPaForward-Orders    hourly 11:00-23:00   batting orders, apart from the test
#
# The test's two tasks run the frozen snapshot in -CodeRoot with its own environment. Batting orders need the
# repo's own capture script and environment, so that task runs from -RepoRoot, with this work landed there.
# A PC that was off at 09:00 runs the morning task once it is back. Disable all three after the read.
[CmdletBinding()]
param(
    [string]$RuntimeRoot = 'E:\model-prediction-runtime',
    [string]$CodeRoot = 'E:\model-prediction-runtime\research\mlb_pa_runs_forward_code',
    [string]$RepoRoot = 'E:\MP',
    [string]$Py = (Join-Path $CodeRoot '.venv\Scripts\python.exe'),
    [string]$RepoPy = (Join-Path $RepoRoot '.venv\Scripts\python.exe'),
    # In the repo's working tree, so the nightly git sync (23:30) commits the chain heads.
    [string]$HeadsFile = (Join-Path $RepoRoot 'outputs\mlb\pa_runs_forward\heads.csv'),
    [string]$User = "$env:USERDOMAIN\$env:USERNAME"
)
$ErrorActionPreference = 'Stop'

$runner = Join-Path $CodeRoot 'scripts\mlb_research\pa_runs_forward\run_forward.py'
$orders = Join-Path $RepoRoot 'scripts\mlb_research\pa_runs_forward\batting_orders\capture_orders.py'
$lineups = Join-Path $RepoRoot 'scripts\capture_mlb_lineups.py'
$vbs = Join-Path $RepoRoot 'scripts\run_silent.vbs'
$chain = Join-Path $RuntimeRoot 'research\mlb_pa_runs_forward\chain.jsonl'
$logs = Join-Path $RuntimeRoot 'research\mlb_pa_runs_forward_logs'

$admin = [Security.Principal.WindowsBuiltInRole]::Administrator
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole($admin)) {
    throw 'S4U registration needs an elevated (administrator) shell; no task was registered.'
}
foreach ($need in $Py, $RepoPy, $runner, $orders, $lineups, $vbs, $chain) {
    if (-not (Test-Path -LiteralPath $need)) { throw "missing: $need; no task was registered." }
}
foreach ($name in 'MlbPaForward-Morning', 'MlbPaForward-Health', 'MlbPaForward-Orders') {
    if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
        throw "$name already exists; no task was registered."
    }
}
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Register-ForwardTask(
    [string]$TaskName, [string]$Command, [string]$Log, [string]$WorkingDirectory, $Triggers, [timespan]$Limit,
    [string]$Description
) {
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Hidden `
        -StartWhenAvailable -MultipleInstances IgnoreNew -Priority 7 -ExecutionTimeLimit $Limit
    # A hidden window's output is lost, so it goes to a log. No double quotes inside the braces: wscript drops them.
    $psArgs = "-WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command `"& { `$env:MODEL_PREDICTION_RUNTIME_ROOT = '$RuntimeRoot'; `$env:OPENBLAS_NUM_THREADS = '1'; $Command 2>&1 | ForEach-Object { (Get-Date -Format s) + ' ' + `$_ } | Out-File -Append -Encoding utf8 '$Log'; exit `$LASTEXITCODE }`""
    $action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument "`"$vbs`" powershell.exe $psArgs" `
        -WorkingDirectory $WorkingDirectory
    $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType S4U
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $Triggers -Settings $settings `
        -Principal $principal -Description $Description | Out-Null
    Write-Output "registered: $TaskName"
}

Register-ForwardTask 'MlbPaForward-Morning' "& '$Py' -I -B -u '$runner' morning --heads '$HeadsFile'" `
(Join-Path $logs 'morning.log') $CodeRoot (New-ScheduledTaskTrigger -Daily -At '09:01') `
(New-TimeSpan -Minutes 90) 'MLB 2027 new-games test: the morning run'

Register-ForwardTask 'MlbPaForward-Health' "& '$Py' -I -B -u '$runner' health" `
(Join-Path $logs 'health.log') $CodeRoot (New-ScheduledTaskTrigger -Daily -At '10:35') `
(New-TimeSpan -Minutes 15) 'MLB 2027 new-games test: health check'

$hourly = New-ScheduledTaskTrigger -Daily -At '11:00'
$hourly.Repetition = (New-ScheduledTaskTrigger -Once -At '11:00' -RepetitionInterval (New-TimeSpan -Hours 1) `
        -RepetitionDuration (New-TimeSpan -Hours 12 -Minutes 30)).Repetition
Register-ForwardTask 'MlbPaForward-Orders' "& '$RepoPy' -u '$orders'" (Join-Path $logs 'orders.log') $RepoRoot `
    $hourly (New-TimeSpan -Minutes 15) 'MLB batting-order capture, apart from the new-games test'
