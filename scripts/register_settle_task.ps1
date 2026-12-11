# register_settle_task.ps1 -- register ONLY ModelPrediction-Settle (2026-12-06).
# Settlement of every open pick (all ledger tiers plus the MLB v9 benchmark) in its own worker at 01:00 and
# 06:00 ET, split out of the daily forecast (operator 2026-12-06). The worker takes the same daily.lock as the
# daily, so a settle and a forecast never write the ledgers at once. Until this task exists, nothing settles the
# main, flat and research ledgers (the daily no longer does), so register it BEFORE or together with the
# run_daily.ps1 change.
#
# Copies the principal, settings and action from the live ModelPrediction-AutoBuyer task and swaps only the
# worker name. It touches no other task and does not start this one. Needs an elevated shell.
#
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_settle_task.ps1
$ErrorActionPreference = 'Stop'
# The copied principal is S4U, which needs an elevated shell. Refuse before changing anything.
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Registering the S4U settle task needs an elevated (administrator) shell; no task was changed.'
}

$NewTaskName = 'ModelPrediction-Settle'
$src = Get-ScheduledTask -TaskName 'ModelPrediction-AutoBuyer'
if ($src.Actions.Count -ne 1) { throw "expected exactly one action on ModelPrediction-AutoBuyer, found $($src.Actions.Count)" }
$srcAction = $src.Actions[0]
$needle = ' run auto-buyer }'
$hits = ([regex]::Matches($srcAction.Arguments, [regex]::Escape($needle))).Count
if ($hits -ne 1) { throw "expected the auto-buyer action to contain '$needle' exactly once, found $hits" }
$newArgs = $srcAction.Arguments.Replace($needle, ' run settle }')
$action = New-ScheduledTaskAction -Execute $srcAction.Execute -Argument $newArgs -WorkingDirectory $srcAction.WorkingDirectory

# 01:00 follows the last late games; 06:00 catches stragglers before the 07:00 daily and the 08:00 buyer start.
$triggers = @('01:00', '06:00') | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }

# The copied settings carry the auto-buyer task's Enabled flag; this task is registered enabled.
$settings = $src.Settings
$settings.Enabled = $true

# -Force replaces an existing task in one call, so a registration that fails never leaves it deleted.
Register-ScheduledTask -TaskName $NewTaskName -Action $action -Trigger $triggers -Settings $settings `
    -Principal $src.Principal -Force `
    -Description 'model-prediction settlement of all open picks (01:00 and 06:00 ET; daily.lock shared with the daily forecast)' | Out-Null

$t = Get-ScheduledTask -TaskName $NewTaskName
Write-Output "registered: $NewTaskName (logon $($t.Principal.LogonType), user $($t.Principal.UserId), state $($t.State))"
Write-Output "action: $($t.Actions[0].Execute) $($t.Actions[0].Arguments)"
foreach ($tr in $t.Triggers) { Write-Output "trigger: start $($tr.StartBoundary)" }
