# set_daily_triggers.ps1 -- change ONLY the run times of ModelPrediction-Daily (operator 2026-12-07: more runs).
# 18x/day: 00:30, then hourly 07:02-23:02 ET. Two minutes past the hour because the NBA pre-tip re-price (every
# 10 minutes) takes daily.lock without waiting and skips while a daily holds it.
# Action, principal and settings are left as they are; the task is not started. Needs an elevated shell.
#
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\set_daily_triggers.ps1
$ErrorActionPreference = 'Stop'
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Changing the S4U daily task needs an elevated (administrator) shell; no task was changed.'
}

$times = @('00:30') + (7..23 | ForEach-Object { '{0:d2}:02' -f $_ })
$triggers = $times | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
Set-ScheduledTask -TaskName 'ModelPrediction-Daily' -Trigger $triggers | Out-Null
$t = Get-ScheduledTask -TaskName 'ModelPrediction-Daily'
Write-Output "ModelPrediction-Daily now has $($t.Triggers.Count) daily triggers"
