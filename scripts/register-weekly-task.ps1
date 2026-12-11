<#
.SYNOPSIS
  Registers (or updates) the "Lagos Rent weekly scrape" task in Windows Task Scheduler.

.DESCRIPTION
  Runs scripts\weekly-scrape.ps1 on Friday inside several one-hour windows - 08:00,
  09:00, 10:00, then 20:00, 21:00, 22:00, 23:00 - each with a random delay of up to
  -RandomDelayMinutes, so the run starts at an unpredictable minute inside a window
  instead of on a fixed clock time.

  The windows exist because the laptop is not always on at one particular hour. The
  first window where it is on and awake runs the scrape; the script then marks the day
  done and the later windows skip themselves. If an attempt fails, a later window
  retries, up to three attempts per Friday.

  -WakeToRun wakes the machine from sleep for a window, so a closed lid does not mean
  a missed week. -StartWhenAvailable runs the task as soon as possible if the machine
  was off for every window.

  Notifications: the run shows a Windows notification when it starts and when it ends.
  That needs the logged-on desktop, so the task keeps -LogonType Interactive: it runs
  while you are logged in, including behind a locked screen, but not after signing out
  or shutting down.

  Remove it with:  Unregister-ScheduledTask -TaskName "Lagos Rent weekly scrape"
#>
param(
    [string]$Day = "Friday",
    [int[]]$Hours = @(8, 9, 10, 20, 21, 22, 23),
    [int]$RandomDelayMinutes = 50,
    [string]$StartDate = ""
)

$ErrorActionPreference = "Stop"
$taskName = "Lagos Rent weekly scrape"
$script = Join-Path $PSScriptRoot "weekly-scrape.ps1"
$repo = Split-Path -Parent $PSScriptRoot

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`"" `
    -WorkingDirectory $repo

# First day the triggers hang from. A window whose hour has already passed today
# simply waits for next week; the later windows still run today.
$base = if ($StartDate) { [datetime]::Parse($StartDate) } else { (Get-Date).Date }
while ($base.DayOfWeek -ne [System.DayOfWeek]$Day) { $base = $base.AddDays(1) }

$triggers = foreach ($hour in $Hours) {
    New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Day -At $base.AddHours($hour) `
        -RandomDelay (New-TimeSpan -Minutes $RandomDelayMinutes)
}

$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun `
    -RunOnlyIfNetworkAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 6) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $taskName `
    -Description "Scrape the last week of Lagos rent listings and load them into the database. Fires in several Friday windows and skips them once a run succeeds." `
    -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Force | Out-Null

$info = Get-ScheduledTaskInfo -TaskName $taskName
$windows = (($Hours | ForEach-Object { "{0:00}:00" -f $_ }) -join ", ")
"Registered '$taskName'."
"  Day:      $Day, windows $windows"
"  Jitter:   0-$RandomDelayMinutes minutes inside each window"
"  Wake:     $(((Get-ScheduledTask -TaskName $taskName).Settings).WakeToRun), logon type: Interactive"
"  Next run: $($info.NextRunTime)"
