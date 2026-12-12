# host_maintenance_elevated.ps1 -- two host fixes from ROADMAP rows 1 and 2. Run from an ELEVATED PowerShell:
#   powershell -NoProfile -ExecutionPolicy Bypass -File E:\MP\scripts\host_maintenance_elevated.ps1 [-ArmMemoryTest]
#
# 1. Optimize Drives: Windows runs ScheduledDefrag (re-trim) whenever the machine is idle, which has landed
#    in the daytime (last run 12-09 10:22 ET) and lined up with scheduled-run stalls. This disables that task
#    and registers a weekly re-trim of E: at 03:30 on Sunday (inside the 02:00-08:00 ET quiet window).
#    To undo: Enable-ScheduledTask -TaskPath '\Microsoft\Windows\Defrag\' -TaskName ScheduledDefrag, then
#    Unregister-ScheduledTask -TaskName 'ModelPrediction-RetrimE'.
# 2. -ArmMemoryTest: arms Windows Memory Diagnostic for the NEXT boot (bcdedit /bootsequence {memdiag}). It does
#    not reboot. Reboot when the live auto-buyer and games are idle: the test takes tens of minutes and the
#    machine is unusable meanwhile. Results land in Event Viewer, System log, source MemoryDiagnostics-Results.
param([switch]$ArmMemoryTest)

$ErrorActionPreference = 'Stop'
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error 'Run this from an elevated (Administrator) PowerShell.'
    exit 1
}

Disable-ScheduledTask -TaskPath '\Microsoft\Windows\Defrag\' -TaskName 'ScheduledDefrag' | Out-Null
Write-Host 'Disabled ScheduledDefrag.'

$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument '-NoProfile -ExecutionPolicy Bypass -Command "Optimize-Volume -DriveLetter E -ReTrim"'
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At '03:30'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 2) -StartWhenAvailable
Register-ScheduledTask -TaskName 'ModelPrediction-RetrimE' -Action $action -Trigger $trigger -Settings $settings `
    -User 'SYSTEM' -RunLevel Highest -Description 'Weekly E: re-trim, moved out of daytime idle runs (ROADMAP row 1)' -Force | Out-Null
Write-Host 'Registered ModelPrediction-RetrimE (Sunday 03:30).'

if ($ArmMemoryTest) {
    bcdedit /bootsequence '{memdiag}'
    if ($LASTEXITCODE -ne 0) { Write-Error 'bcdedit failed'; exit 1 }
    Write-Host 'Memory test armed for the next boot. Nothing was rebooted.'
}
