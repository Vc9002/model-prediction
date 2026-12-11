# model-prediction settlement runner (own scheduled task: 01:00 and 06:00 ET, 2026-12-06).
# Settles ALL open picks (every ledger tier) and the MLB v9 benchmark. It used to be steps 1 and 1c of
# run_daily.ps1, which ran 11 times a day; the forecast no longer waits for it. Takes the SAME daily.lock as
# the daily run (supervisor lease -> daily.lock -> auto_buyer.lock, the order auto_buyer_lock.py documents), so a
# settle and a forecast never write the ledgers at once. Re-running is safe: settlement is idempotent.
$ErrorActionPreference = 'Continue'

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$Py = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$ScriptPath = $MyInvocation.MyCommand.Path

# Re-entry runs with the lock-held marker set and skips this wrapper. A daily forecast takes 13-46 minutes,
# so a settle that starts during it waits up to 45 minutes for the lock rather than being skipped.
if ($env:MODEL_PREDICTION_DAILY_LOCK_HELD -ne '1') {
    $env:MODEL_PREDICTION_DAILY_LOCK_HELD = '1'
    $env:PYTHONPATH = 'src' + $(if ($env:PYTHONPATH) { ';' + $env:PYTHONPATH } else { '' })
    $RuntimeRoot = if ($env:MODEL_PREDICTION_RUNTIME_ROOT) { $env:MODEL_PREDICTION_RUNTIME_ROOT.Trim() } else { 'data' }
    & $Py -m model_prediction.daily_lock --lock (Join-Path $RuntimeRoot 'locks\daily.lock') `
        --wait-seconds 2700 -- `
        powershell -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -File $ScriptPath
    exit $LASTEXITCODE
}

function Get-NewYorkDate([int]$OffsetDays = 0) {
    $tz = [TimeZoneInfo]::FindSystemTimeZoneById('Eastern Standard Time')
    $now = [TimeZoneInfo]::ConvertTimeFromUtc((Get-Date).ToUniversalTime(), $tz)
    return $now.AddDays($OffsetDays).ToString('yyyy-MM-dd')
}

function Write-Log([string]$Message) {
    Add-Content -Path $Log -Value $Message -Encoding utf8
}

# Runs a python command with PYTHONPATH set, appending its output to the log. Returns its exit code.
function Invoke-Step([string[]]$PyArgs, [string]$PythonPath = 'src') {
    $env:PYTHONPATH = $PythonPath
    $env:PYTHONFAULTHANDLER = '1'
    & $Py @PyArgs 2>&1 | Out-File -FilePath $Log -Append -Encoding utf8
    return $LASTEXITCODE
}

$RunDate = Get-NewYorkDate
$env:MODEL_PREDICTION_HANG_DUMP_SECONDS = '1200'
$Log = "data\logs\settle_$RunDate.log"
New-Item -ItemType Directory -Force -Path 'data\logs' | Out-Null

# Load .env (KEY=VALUE lines), as run_daily.ps1 does.
if (Test-Path '.env') {
    foreach ($line in Get-Content '.env') {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            $value = $Matches[2].Trim('"').Trim("'")
            [Environment]::SetEnvironmentVariable($Matches[1], $value, 'Process')
        }
    }
}

$Stopwatch = [Diagnostics.Stopwatch]::StartNew()
Write-Log "=== model-prediction settle $RunDate (America/New_York) ==="
Write-Log ("Started: " + (Get-Date -Format o))

# The scheduled job runs the live working tree, which can be mid-edit: stop before settling on a broken tree.
$PreflightExit = Invoke-Step @('-c', 'import model_prediction.cli; from model_prediction.config import load_config; load_config()')
if ($PreflightExit -ne 0) {
    Write-Log "PREFLIGHT FAILED (exit $PreflightExit): config or CLI import is broken; nothing was settled."
    exit 1
}

Write-Log '--- Settlement ---'
$Stopwatch.Restart()
$SettleExit = Invoke-Step @('-m', 'model_prediction.cli', 'settle', '--all-unsettled')
Write-Log "Settlement exit code: $SettleExit"
Write-Log ("Settlement took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

# The gate exits 20 to skip off season; any other exit code, a crash included, runs the step.
Write-Log '--- MLB v9 benchmark settlement ---'
$Stopwatch.Restart()
$GateExit = Invoke-Step @('scripts/mlb_v9_step_gate.py', 'settle') 'src;.'
if ($GateExit -eq 20) {
    $V9SettleExit = 0
    Write-Log 'MLB v9 settlement skipped by the season gate'
} else {
    $V9SettleExit = Invoke-Step @('scripts/forecast_mlb_v9_benchmark.py', '--settle') 'src;.'
}
Write-Log "MLB v9 settlement exit code: $V9SettleExit"
Write-Log ("MLB v9 settlement took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

Write-Log ("Finished: " + (Get-Date -Format o))
Write-Log "Exit codes -- settle: $SettleExit, v9_settle: $V9SettleExit"
if ($SettleExit -ne 0 -or $V9SettleExit -ne 0) {
    exit 1
}
exit 0
