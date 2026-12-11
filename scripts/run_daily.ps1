# model-prediction daily runner -- Windows port of run_daily.sh.
# Settlement is NOT part of this run: scripts/run_settle.ps1 settles at 01:00 and 06:00 ET.
# Step 2: Unified slate + forecast:
#   - MLB/WNBA qualified calls -> main
#   - all learned US-sport candidates -> flat
#   - soccer/esports/KBO/NPB -> research, valid subset -> gated research
# Re-running is safe: clears and replaces today's picks on each run.
$ErrorActionPreference = 'Continue'

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$Py = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$ScriptPath = $MyInvocation.MyCommand.Path

# Hold one lock for the whole ingest/forecast workflow (the settle run takes the same one).
# Re-entry runs with the lock-held marker set and skips this wrapper.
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

# Runs a python command with PYTHONPATH set, appending its output to the log.
# Returns the command's exit code.
function Invoke-Step([string[]]$PyArgs, [string]$PythonPath = 'src') {
    $env:PYTHONPATH = $PythonPath
    # A hard crash inside python312.dll (0xC0000005 on 2026-11-10 18:09 and
    # 2026-11-11 16:10, same fault offset) prints nothing, so the log carried only
    # an exit code. faulthandler writes the Python stack of every thread on a fatal
    # error, which is the only evidence of what was running when it died.
    $env:PYTHONFAULTHANDLER = '1'
    & $Py @PyArgs 2>&1 | Out-File -FilePath $Log -Append -Encoding utf8
    return $LASTEXITCODE
}

# The MLB v9 benchmark step cost 35 to 55 s per run in the daily logs even with no MLB game to record.
# The gate exits 20 to skip it; any other exit code, a crash included, runs it, so only a clean
# "off season" answer can skip.
function Test-V9StepSkipped([string]$Mode) {
    $gateExit = Invoke-Step @('scripts/mlb_v9_step_gate.py', $Mode) 'src;.'
    return ($gateExit -eq 20)
}

$RunDate = Get-NewYorkDate
$Yesterday = Get-NewYorkDate -1
$BackfillFrom = Get-NewYorkDate -7
$BackfillTo = Get-NewYorkDate -2
# A command still running after 20 minutes prints its thread stacks into the log, and again every 20,
# so a run killed at the supervisor's hour limit shows where it was. A healthy unified step has taken
# 18 minutes, and the hour also covers the lock wait and the other steps, hence not longer.
$env:MODEL_PREDICTION_HANG_DUMP_SECONDS = '1200'
$Log = "data\logs\daily_$RunDate.log"
New-Item -ItemType Directory -Force -Path 'data\logs' | Out-Null

# Load .env (KEY=VALUE lines), the equivalent of `set -a; source .env`.
if (Test-Path '.env') {
    foreach ($line in Get-Content '.env') {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            $value = $Matches[2].Trim('"').Trim("'")
            [Environment]::SetEnvironmentVariable($Matches[1], $value, 'Process')
        }
    }
}

$Stopwatch = [Diagnostics.Stopwatch]::StartNew()
Write-Log "=== model-prediction daily $RunDate (America/New_York) ==="
Write-Log ("Started: " + (Get-Date -Format o))

# -- Preflight ----------------------------------------------------------------
# The scheduled job runs the live working tree, which can be mid-edit. A
# config/model.yaml validation error or a SyntaxError/ImportError in the CLI
# package makes every step below fail identically (the 2026-10-24 01:00 EDT run
# spent 53 minutes on 17 identical tracebacks), so stop before step 1 instead.
$PreflightExit = Invoke-Step @('-c', 'import model_prediction.cli; from model_prediction.config import load_config; load_config()')
if ($PreflightExit -ne 0) {
    Write-Log "PREFLIGHT FAILED (exit $PreflightExit): config or CLI import is broken; no step was run."
    exit 1
}

# -- Steps 1 and 1c: Settlement moved out (2026-12-06) -----------------------
# Settlement and the MLB v9 benchmark settlement run in their own scheduled worker, scripts/run_settle.ps1
# (task ModelPrediction-Settle, 01:00 and 06:00 ET, same daily.lock). The forecast no longer waits for them.
Write-Log '--- Settlement runs in its own task (run_settle.ps1, 01:00 and 06:00 ET); not part of this run ---'

# -- Step 1b: Historical game ingestion --------------------------------------
# Yesterday and today are both ingested so a single missed run self-heals.
# Each sport writes its own dataset, so sports run as parallel jobs; each
# sport's two dates stay sequential to avoid racing on the same file.
Write-Log '--- Step 1b: Historical game ingestion ---'
$Stopwatch.Restart()
$Sports = @('mlb', 'nba', 'wnba', 'nfl', 'ncaaf', 'ncaab', 'tennis')
$IngestExit = 0
# One job per sport (each pays the ~12s CLI import once per date, and the
# imports overlap instead of queueing 14 deep). Output is collected per job so
# lines from different sports do not interleave in the log.
$env:PYTHONPATH = 'src'
$IngestJobs = foreach ($sport in $Sports) {
    Start-Job -ArgumentList $Py, $RepoRoot, $sport, $Yesterday, $RunDate, $BackfillFrom, $BackfillTo -ScriptBlock {
        param($Py, $RepoRoot, $sport, $d1, $d2, $from, $to)
        Set-Location $RepoRoot
        # Seven interpreters import numpy/scipy at once; OpenBLAS reserves a
        # per-thread buffer pool per process (12 cores here), and the 00:30 ET
        # runs on 2026-11-11 and 2026-11-12 died with "OpenBLAS error: Memory
        # allocation still failed after 10 retries" / MemoryError. Ingestion
        # does no linear algebra, so one BLAS thread costs nothing.
        $env:OPENBLAS_NUM_THREADS = '1'
        $env:OMP_NUM_THREADS = '1'
        $worst = 0
        foreach ($d in @($d1, $d2)) {
            & $Py -m model_prediction.cli ingest --sport $sport --date $d 2>&1
            if ($LASTEXITCODE -ne 0) { $worst = $LASTEXITCODE }
        }
        # A day of failed runs used to lose that slate's finals for good. Dates already complete are
        # read from cache. No new date is started after 45 s (one slow date can still overrun), and the
        # exit code does not fail the step. Tennis is switched off and its history file is large.
        if ($sport -ne 'tennis') {
            & $Py -m model_prediction.cli bootstrap --sport $sport --from $from --to $to --max-seconds 45 2>&1
            if ($LASTEXITCODE -ne 0) { "backfill $sport exit code: $LASTEXITCODE" }
        }
        "INGEST_EXIT=$worst"
    }
}
foreach ($job in $IngestJobs) {
    # Written as it arrives: collecting first lost everything, stack dump included, when a job hung
    # until the supervisor killed the run.
    $code = 1
    Receive-Job -Job $job -Wait -AutoRemoveJob | ForEach-Object {
        if ($_ -match '^INGEST_EXIT=') { $code = [int]($_ -replace '^INGEST_EXIT=', '') } else { $_ }
    } | Out-File -FilePath $Log -Append -Encoding utf8
    if ($code -ne 0) { $IngestExit = $code }
}
Write-Log "Ingestion exit code: $IngestExit"
Write-Log ("Ingestion took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

# -- Step 1d: Automated Model Calibration ------------------------------------
Write-Log '--- Step 1d: Automated Model Calibration ---'
$Stopwatch.Restart()
$CalibrateExit = Invoke-Step @('-m', 'model_prediction.cli', 'calibrate', '--all', '--update-artifacts')
Write-Log "Calibration exit code: $CalibrateExit"
Write-Log ("Calibration took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

# -- Step 2: Unified daily forecast ------------------------------------------
Write-Log '--- Step 2: Unified slate + main/flat/research forecasts ---'
$Stopwatch.Restart()
$DailyExit = Invoke-Step @('-m', 'model_prediction.cli', 'daily', '--date', $RunDate, '--skip-settlement')
Write-Log "Unified daily exit code: $DailyExit"
# The unified step supersedes today's open pre-game picks BEFORE it recomputes them,
# so a hard crash (negative NTSTATUS exit, e.g. -1073741819) leaves those games with
# no open picks until the next scheduled run: the 2026-11-11 16:10 crash left tonight's
# slate at 4 NBA / 18 NCAAB rows against 20 / 93 from the prior run, hours before tip-off.
# Retry once, only for a native crash. An ordinary exit 1 (integrity alarm after a
# fail-soft completion) already wrote its picks and would just repeat identically.
if ($DailyExit -lt 0) {
    Write-Log "Unified daily crashed natively (exit $DailyExit); retrying once to restore the cleared picks."
    $DailyExit = Invoke-Step @('-m', 'model_prediction.cli', 'daily', '--date', $RunDate, '--skip-settlement')
    Write-Log "Unified daily retry exit code: $DailyExit"
}
Write-Log ("Unified daily took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

# -- Step 2b: MLB v9 Challenger flat forecast --------------------------------
Write-Log '--- Step 2b: MLB v9 Challenger flat forecast ---'
$Stopwatch.Restart()
if (Test-V9StepSkipped 'forecast') {
    $V9ForecastExit = 0
    Write-Log 'MLB v9 forecast skipped by the season gate'
} else {
    $V9ForecastExit = Invoke-Step @('scripts/forecast_mlb_v9_benchmark.py') 'src;.'
}
Write-Log "MLB v9 forecast exit code: $V9ForecastExit"
Write-Log ("MLB v9 forecast took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

# -- Step 2c: Automated Health and Data Gap Monitor ---------------------------
Write-Log '--- Step 2c: Automated Health and Data Gap Monitor ---'
$Stopwatch.Restart()
$HealthExit = Invoke-Step @('scripts/health_and_data_gap_monitor.py', '--auto-heal') 'src;.'
Write-Log "Health monitor exit code: $HealthExit"
Write-Log ("Health monitor took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

# -- Step 3: Automated Log Retention and WAL Checkpointing --------------------
Write-Log '--- Step 3: Automated Log Retention and WAL Maintenance ---'
$Stopwatch.Restart()
$MaintenanceExit = Invoke-Step @('scripts/rotate_logs.py', '--max-age-days', '14') 'src;.'
Write-Log "Log maintenance exit code: $MaintenanceExit"
Write-Log ("Log maintenance took: {0}s" -f [int]$Stopwatch.Elapsed.TotalSeconds)

Write-Log ("Finished: " + (Get-Date -Format o))
Write-Log "Exit codes -- ingest: $IngestExit, calibrate: $CalibrateExit, daily: $DailyExit, v9_forecast: $V9ForecastExit, health: $HealthExit, maintenance: $MaintenanceExit"

if ($IngestExit -ne 0 -or $CalibrateExit -ne 0 -or $DailyExit -ne 0 -or $V9ForecastExit -ne 0 -or $HealthExit -ne 0 -or $MaintenanceExit -ne 0) {
    exit 1
}
exit 0
