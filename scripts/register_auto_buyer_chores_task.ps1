# register_auto_buyer_chores_task.ps1 -- register ONLY ModelPrediction-AutoBuyerChores (2026-12-05).
# Live-book settlement and the NCAAB pre-tip close capture in their own worker, every 5 minutes from
# 08:00 for 18 hours. Places no orders. Until it completes runs, the auto-buyer worker keeps doing both.
#
# Copies the principal, settings and action from the live ModelPrediction-AutoBuyer task and swaps only
# the worker name. It touches no other task and does not start this one. Needs an elevated shell.
#
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_auto_buyer_chores_task.ps1
$ErrorActionPreference = 'Stop'
# The copied principal is S4U, which needs an elevated shell. Refuse before unregistering anything.
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Registering the S4U chores task needs an elevated (administrator) shell; no task was changed.'
}

$NewTaskName = 'ModelPrediction-AutoBuyerChores'
$src = Get-ScheduledTask -TaskName 'ModelPrediction-AutoBuyer'
if ($src.Actions.Count -ne 1) { throw "expected exactly one action on ModelPrediction-AutoBuyer, found $($src.Actions.Count)" }
$srcAction = $src.Actions[0]
$needle = ' run auto-buyer }'
$hits = ([regex]::Matches($srcAction.Arguments, [regex]::Escape($needle))).Count
if ($hits -ne 1) { throw "expected the auto-buyer action to contain '$needle' exactly once, found $hits" }
$newArgs = $srcAction.Arguments.Replace($needle, ' run auto-buyer-chores }')
$action = New-ScheduledTaskAction -Execute $srcAction.Execute -Argument $newArgs -WorkingDirectory $srcAction.WorkingDirectory

# 70 s after the 2-minute live worker's clock: started on the same second, every tenth live run waited
# about 28 s for the settle to release auto_buyer_live.lock (measured 2026-12-05).
# A daily trigger cannot take a repetition directly, so borrow one from a -Once trigger (same as the auto-buyer).
$trigger = New-ScheduledTaskTrigger -Daily -At '08:01:10'
$trigger.Repetition = (New-ScheduledTaskTrigger -Once -At '08:01:10' -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Hours 18)).Repetition

# The copied settings carry the auto-buyer task's Enabled flag; this task is registered enabled.
$settings = $src.Settings
$settings.Enabled = $true

# -Force replaces an existing task in one call, so a registration that fails can never leave the
# task deleted (removing it first and then registering would).
Register-ScheduledTask -TaskName $NewTaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $src.Principal -Force `
    -Description 'model-prediction auto-buyer chores: live-book settlement and NCAAB close capture (places no orders)' | Out-Null

$t = Get-ScheduledTask -TaskName $NewTaskName
Write-Output "registered: $NewTaskName (logon $($t.Principal.LogonType), user $($t.Principal.UserId), priority $($t.Settings.Priority), state $($t.State))"
Write-Output "action: $($t.Actions[0].Execute) $($t.Actions[0].Arguments)"
Write-Output "trigger: start $($t.Triggers[0].StartBoundary) every $($t.Triggers[0].Repetition.Interval) for $($t.Triggers[0].Repetition.Duration)"
