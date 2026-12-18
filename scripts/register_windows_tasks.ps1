# register_windows_tasks.ps1 -- schedule the model-prediction workers (Windows).
# Windows counterpart of the launchd plists in ops/launchd/. Every scheduled
# run goes through run_supervisor, which owns the leases and records each run.
# The auto-buyer runs every 5 minutes. It places real orders only for operator-set live cohorts
# (or the legacy mode=live without cohorts) while enabled; see CLAUDE.md "What this project is".
# Existing tasks with these names are replaced. Every live ModelPrediction-* worker task runs S4U
# (checked 2026-11-25), so S4U is the default: the old Interactive default silently switched them
# to run only while the user is logged on. Pass -LogonType Interactive only on purpose. Registering
# S4U tasks may need an elevated shell. To add one task without touching the others, use its own
# script (scripts/register_auto_buyer_cancel_task.ps1 for the cancel backstop). Research tasks that are not
# supervisor workers have their own opt-in scripts and are not registered here: register_cfbd_snapshot_task.ps1,
# register_nfl_e3_snapshot_task.ps1 (NFL E3 forward snapshot, counts only).
param(
    [ValidateSet('Interactive', 'S4U')]
    [string]$LogonType = 'S4U',
    [string]$User = $env:USERNAME
)
$ErrorActionPreference = 'Stop'
# Register-WorkerTask unregisters each task before registering it, so a non-elevated S4U run
# would delete the live Daily task and then fail to recreate it. Refuse before touching any task.
if ($LogonType -eq 'S4U' -and -not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'S4U registration needs an elevated (administrator) shell; no task was changed.'
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$RuntimeRoot = if ($env:MODEL_PREDICTION_RUNTIME_ROOT) { $env:MODEL_PREDICTION_RUNTIME_ROOT.Trim() } else { Join-Path $RepoRoot 'data' }
$Py = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 6) -MultipleInstances IgnoreNew -Hidden

function Register-WorkerTask([string]$TaskName, [string]$Worker, $Triggers, [string]$Description) {
    $vbs = Join-Path $RepoRoot 'scripts\run_silent.vbs'
    $psArgs = "-WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -Command `"& { `$env:MODEL_PREDICTION_RUNTIME_ROOT = '$RuntimeRoot'; `$env:MODEL_PREDICTION_LEDGER_AUTHORITY = 'sqlite'; & '$Py' -m model_prediction.run_supervisor run $Worker }`""
    $action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument "`"$vbs`" powershell.exe $psArgs" -WorkingDirectory $RepoRoot
    $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType $LogonType
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $Triggers -Settings $Settings `
        -Principal $principal -Description $Description | Out-Null
    Write-Output "registered: $TaskName ($Worker, $LogonType, Hidden)"
}

# Daily picks: 18x/day (operator 2026-12-07: more runs, once the run was down to ~5 minutes). 00:30 creates the next
# slate; then hourly 07:02-23:02. Two minutes past the hour because the NBA pre-tip re-price (every 5 minutes)
# skips while a daily holds daily.lock. Settlement is its own task (ModelPrediction-Settle below). If a run outlives
# the next trigger, the supervisor's lease skips that one (exit 75). Same times as scripts/set_daily_triggers.ps1.
$dailyTriggers = (@('00:30') + (7..23 | ForEach-Object { '{0:d2}:02' -f $_ })) | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
Register-WorkerTask 'ModelPrediction-Daily' 'daily' $dailyTriggers 'model-prediction daily pipeline (ingest, calibrate, forecast)'

# Settlement of every open pick (all ledger tiers plus the MLB v9 benchmark): 01:00 after the late games and 06:00
# before the 07:00 daily and the 08:00 buyer (operator 2026-12-06). Shares daily.lock with the daily, so the two
# never write the ledgers at once; a settle that starts behind a running forecast waits up to 45 minutes.
$settleTriggers = @('01:00', '06:00') | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
Register-WorkerTask 'ModelPrediction-Settle' 'settle' $settleTriggers 'model-prediction settlement of all open picks (01:00 and 06:00 ET, daily.lock shared)'

# Model calibration: 4x/day. It reads settled rows only, so the 07:00 run is the first to see the night's settlement.
$calibrateTriggers = @('01:00', '07:00', '13:00', '19:00') | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
Register-WorkerTask 'ModelPrediction-Calibrate' 'calibrate' $calibrateTriggers 'model-prediction calibration tournament and drift monitor'

# Production canary and rebuild shadow: every 3 hours, per their launcher headers.
$threeHourly = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(5) -RepetitionInterval (New-TimeSpan -Hours 3) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-WorkerTask 'ModelPrediction-Production' 'production' $threeHourly 'model-prediction production canary (predict)'
# Rebuild shadow: frozen 2026-11-13 (operator directive, scope narrowed; see CLAUDE.md
# 'Scope'). The live task was disabled in place, not deleted; re-registering must not
# re-enable it. Uncomment both lines to thaw.
# $threeHourly2 = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(35) -RepetitionInterval (New-TimeSpan -Hours 3) -RepetitionDuration (New-TimeSpan -Days 3650)
# Register-WorkerTask 'ModelPrediction-RebuildShadow' 'rebuild-shadow' $threeHourly2 'model-prediction rebuild shadow (isolated, no production writes)'

# Offsite backup: 03:00 daily, matching com.vc.model-backup-offsite.plist.
$vbs = Join-Path $RepoRoot 'scripts\run_silent.vbs'
$backupAction = New-ScheduledTaskAction -Execute 'wscript.exe' `
    -Argument "`"$vbs`" powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -File `"$RepoRoot\scripts\backup_offsite_sync.ps1`"" -WorkingDirectory $RepoRoot
$backupTrigger = New-ScheduledTaskTrigger -Daily -At '03:00'
Unregister-ScheduledTask -TaskName 'ModelPrediction-BackupOffsite' -Confirm:$false -ErrorAction SilentlyContinue
$backupPrincipal = New-ScheduledTaskPrincipal -UserId $User -LogonType $LogonType
Register-ScheduledTask -TaskName 'ModelPrediction-BackupOffsite' -Action $backupAction -Trigger $backupTrigger -Settings $Settings `
    -Principal $backupPrincipal -Description 'model-prediction runtime DB backup + offsite copy' | Out-Null
Write-Output "registered: ModelPrediction-BackupOffsite ($LogonType)"

# Auto-buyer: every 5 minutes from 08:00 to 02:00 local (the live window is 35 minutes before the start, so it needs
# several looks per game; nothing starts between 02:00 and 09:00 ET, and 08:00 still covers NFL London 09:30 kickoffs).
# Was 15 minutes until 2026-11-28, when a pick appended 14 minutes before a tip had no look before the tip.
# The settings above say -MultipleInstances IgnoreNew: Task Scheduler never starts a trigger while the previous run
# is alive (no exit-75 row; the supervisor lease and auto_buyer.lock are the second and third guards), so a run
# longer than 5 minutes skips triggers and the real cadence is the run time rounded up to the next 5-minute mark.
# A daily trigger cannot take a repetition directly, so borrow one from a -Once trigger.
$autoBuyerTriggers = New-ScheduledTaskTrigger -Daily -At '08:00'
$autoBuyerTriggers.Repetition = (New-ScheduledTaskTrigger -Once -At '08:00' -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Hours 18)).Repetition
Register-WorkerTask 'ModelPrediction-AutoBuyer' 'auto-buyer' $autoBuyerTriggers 'model-prediction auto-buyer (paper cohorts, plus operator-set live cohorts)'

# Auto-buyer chores: live-book settlement and the NCAAB close capture, every 5 minutes on the buyer's
# clock (2026-12-05). Places no orders. One-off registration: register_auto_buyer_chores_task.ps1.
# 70 s after the live worker's two-minute clock, so its settle never holds the live lock at a live run's start.
$autoBuyerChoresTrigger = New-ScheduledTaskTrigger -Daily -At '08:01:10'
$autoBuyerChoresTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '08:01:10' -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Hours 18)).Repetition
Register-WorkerTask 'ModelPrediction-AutoBuyerChores' 'auto-buyer-chores' $autoBuyerChoresTrigger 'model-prediction auto-buyer chores (live settlement, NCAAB close capture; places no orders)'

# Auto-buyer cancel backstop: every 2 minutes over the auto-buyer's own 08:00-02:00 window (quick-261125-hih
# D-01/D-02). Cancel-only: by order id, it cancels live resting fallbacks whose game starts within 30 s, and
# every one while the buyer is disabled. The GTD expiry at start minus 90 s is the primary mechanism.
$autoBuyerCancelTrigger = New-ScheduledTaskTrigger -Daily -At '08:00'
$autoBuyerCancelTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '08:00' -RepetitionInterval (New-TimeSpan -Minutes 2) -RepetitionDuration (New-TimeSpan -Hours 18)).Repetition
Register-WorkerTask 'ModelPrediction-AutoBuyerCancel' 'auto-buyer-cancel' $autoBuyerCancelTrigger 'model-prediction auto-buyer cancel backstop (cancel-only by order id, own lock, never places orders)'

# Auto-buyer LIVE worker: every 2 minutes over the same 08:00-02:00 window (2026-11-28). It runs ONLY the live cohort
# pass, in its own supervisor lease and auto_buyer_live.lock, so live buys never wait behind the 5-minute worker's paper
# passes, trials and captures (400-973 s on a busy night, with IgnoreNew dropping every trigger meanwhile). It exits 0
# at once unless the state key live_pass_split is true, so registering it changes nothing until the operator flips
# the key; while the key is true the 5-minute worker skips the live pass. To add only this task, use
# scripts/register_auto_buyer_live_task.ps1 (this script re-registers every task).
$autoBuyerLiveTrigger = New-ScheduledTaskTrigger -Daily -At '08:00'
$autoBuyerLiveTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '08:00' -RepetitionInterval (New-TimeSpan -Minutes 2) -RepetitionDuration (New-TimeSpan -Hours 18)).Repetition
Register-WorkerTask 'ModelPrediction-AutoBuyerLive' 'auto-buyer-live' $autoBuyerLiveTrigger 'model-prediction auto-buyer live cohort pass (own lock; inert until live_pass_split is true)'

# NBA pre-tip capture: every 5 minutes from 11:00 to 02:00 local (this host runs on Eastern time),
# so each game gets ESPN odds and Polymarket quotes up to about 5 minutes before a :00/:30 tip (NBA v10
# plan Phase 0.1). The :00/:05 offset is load-bearing since 2026-12-10: the :55 and :25 runs must write
# their re-price before the live buyer's pass about 2 minutes before tip. A :57 start was too late: the
# capture took about 75 s with four games close, past the re-price's 120 s cutoff.
# A daily trigger cannot take a repetition directly, so borrow one from a -Once trigger.
$nbaPretipTrigger = New-ScheduledTaskTrigger -Daily -At '11:00'
$nbaPretipTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '11:00' -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Hours 15)).Repetition
Register-WorkerTask 'ModelPrediction-NbaPretipCapture' 'nba-pretip-capture' $nbaPretipTrigger 'model-prediction NBA pre-tip ESPN odds and Polymarket quote capture'

# nba-total-v15-deep day features (Flat paper challenger): :12 and :42 from 07:12 to 23:42 local, so a
# rebuild after new injury news is on disk before the next hourly daily run at :02. Exits in seconds
# when nothing changed or there are no games.
$nbaV15DeepTrigger = New-ScheduledTaskTrigger -Daily -At '07:12'
$nbaV15DeepTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '07:12' -RepetitionInterval (New-TimeSpan -Minutes 30) -RepetitionDuration (New-TimeSpan -Hours 17)).Repetition
Register-WorkerTask 'ModelPrediction-NbaTotalV15DeepDay' 'nba-total-v15-deep-day' $nbaV15DeepTrigger 'model-prediction NBA total v15-deep pregame feature build (paper challenger)'

# NCAAF pre-kickoff close capture: every 10 minutes from 09:09 to 01:09 local (Eastern), so each
# game's own contracts plus its moneyline and most balanced spread/total are quoted two or three
# times in the last 25 minutes before kickoff (settlement's close; quick 261121-pkc). The :09 offset
# keeps it off the minutes that share the gateway's per-IP rate limit when it matters: the NBA capture
# (every 5 minutes at :00/:05) and the live buyer's even-minute passes (:28/:58 are about 2 minutes
# before NBA tips). Off-days are free: a run with no game in its window makes no exchange request.
$ncaafPrekickoffTrigger = New-ScheduledTaskTrigger -Daily -At '09:09'
$ncaafPrekickoffTrigger.Repetition = (New-ScheduledTaskTrigger -Once -At '09:09' -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Hours 16)).Repetition
Register-WorkerTask 'ModelPrediction-NcaafPrekickoffCapture' 'ncaaf-prekickoff-capture' $ncaafPrekickoffTrigger 'model-prediction NCAAF pre-kickoff Polymarket close capture'
