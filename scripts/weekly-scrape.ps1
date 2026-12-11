<#
.SYNOPSIS
  Weekly scrape-and-load, run by Windows Task Scheduler on this machine.

.DESCRIPTION
  Runs `entrypoints.cli weekly-scrape`, which applies migrations, scrapes rent
  listings from the last N days, loads them into the database named by
  DATABASE_URL in .env, and recomputes weekly price snapshots.
  Output goes to logs\weekly-scrape-<timestamp>.log; logs older than 60 days are removed.

  The task fires in several one-hour windows on Friday (see
  scripts\register-weekly-task.ps1) so it can start whenever the laptop happens to be
  on. This script is what makes that safe:
    - it skips a window when an earlier window already succeeded today,
    - it retries in a later window when an attempt failed,
    - it stops after -MaxAttempts failures in one day,
    - it shows a Windows notification when a run starts and when it ends,
    - it opens a terminal window with a live progress bar (scripts\scrape-progress.ps1).
      Closing that window never stops the scrape; -NoProgressWindow skips it.

  A run that dies on a network or database hiccup - "could not translate host name"
  after a wake-up is the usual one - is retried in place before the window is spent.

  Register the schedule once with scripts\register-weekly-task.ps1.
#>
param(
    [int]$SinceDays = 7,
    [int]$MaxPages = 30,
    [string]$Site = "all",
    [string]$TriggeredBy = "laptop-schedule",
    [int]$MaxAttempts = 3,
    [int]$Retries = 2,
    [int]$RetryDelaySeconds = 45,
    [switch]$NoProgressWindow
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$logDir = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ("weekly-scrape-{0}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))

# Today's progress, so the other windows know whether to run: "<yyyy-MM-dd> <succeeded> <attempts>".
$stateFile = Join-Path $logDir "weekly-scrape-state.txt"

function Write-Log([string]$line) {
    "[$(Get-Date -Format s)] $line" | Out-File $log -Append -Encoding utf8
}

function Show-Toast([string]$title, [string]$message) {
    # A toast needs the logged-on desktop, which is why the task uses the Interactive
    # logon type. If no session is available the run still proceeds; only the popup is lost.
    try {
        [void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
        $template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(
            [Windows.UI.Notifications.ToastTemplateType]::ToastText02)
        $texts = $template.GetElementsByTagName("text")
        [void]$texts.Item(0).AppendChild($template.CreateTextNode($title))
        [void]$texts.Item(1).AppendChild($template.CreateTextNode($message))
        $toast = [Windows.UI.Notifications.ToastNotification]::new($template)
        $appId = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)
    } catch {
        Write-Log "Could not show the notification '$title': $($_.Exception.Message)"
    }
}

$today = (Get-Date).ToString("yyyy-MM-dd")
$succeededToday = $false
$attempts = 0
if (Test-Path $stateFile) {
    $state = (Get-Content $stateFile -ErrorAction SilentlyContinue) -split "\s+"
    if ($state.Count -ge 3 -and $state[0] -eq $today) {
        $succeededToday = $state[1] -eq "1"
        $attempts = [int]$state[2]
    }
}

if ($succeededToday) {
    Write-Log "Today ($today) already finished successfully; skipping this window."
    exit 0
}
if ($attempts -ge $MaxAttempts) {
    Write-Log "Already tried $attempts time(s) today without success; skipping this window."
    exit 0
}

$attempts++
Set-Content -Path $stateFile -Value "$today 0 $attempts" -Encoding utf8

# The scrape writes its live progress here so the viewer window can draw a bar without
# polling the database (the same numbers the admin dashboard shows).
$progressFile = Join-Path $logDir "scrape-progress.json"
$env:SCRAPE_PROGRESS_FILE = $progressFile
Remove-Item $progressFile -Force -ErrorAction SilentlyContinue

if (-not $NoProgressWindow) {
    $viewer = Join-Path $PSScriptRoot "scrape-progress.ps1"
    try {
        # A separate window on purpose: closing it must never stop the scrape, and a
        # retry reuses the same window because it follows this script's pid.
        Start-Process -FilePath "powershell.exe" -ArgumentList @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$viewer`"", "-ParentPid", $PID
        ) | Out-Null
    } catch {
        Write-Log "Could not open the progress window: $($_.Exception.Message)"
    }
}

$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe" }

$env:PYTHONIOENCODING = "utf-8"
Write-Log "Starting weekly scrape (since $SinceDays days, max $MaxPages pages, site $Site, attempt $attempts of $MaxAttempts)"

Show-Toast "Lagos Rent scrape started" ("Attempt {0} of {1} at {2}. It runs in the background." -f $attempts, $MaxAttempts, (Get-Date -Format "HH:mm"))

# Run through cmd so the app's stderr logging goes straight to the file. Windows PowerShell 5.1
# would otherwise turn every stderr line into an error record. The exit code decides success.
$cmdLine = "`"$uv`" run python -m entrypoints.cli weekly-scrape --since-days $SinceDays --max-pages $MaxPages --site $Site --triggered-by $TriggeredBy >> `"$log`" 2>&1"
$try = 0
do {
    $try++
    cmd.exe /d /c $cmdLine
    $code = $LASTEXITCODE
    if ($code -ne 0 -and $try -le $Retries) {
        # Waking up can leave the resolver or the database briefly unreachable; a short
        # pause usually clears it, and the scrape resumes from the pages it already saved.
        Write-Log "Try $try failed with exit code $code; retrying in $RetryDelaySeconds s"
        Start-Sleep -Seconds $RetryDelaySeconds
    }
} while ($code -ne 0 -and $try -le $Retries)

if ($code -eq 0) {
    Set-Content -Path $stateFile -Value "$today 1 $attempts" -Encoding utf8
    Write-Log "Finished with exit code 0"
    Show-Toast "Lagos Rent scrape finished" ("Success at {0}. The remaining Friday windows are skipped." -f (Get-Date -Format "HH:mm"))
} else {
    Write-Log "Finished with exit code $code (attempt $attempts of $MaxAttempts)"
    Show-Toast "Lagos Rent scrape failed" ("Exit code {0}, attempt {1} of {2}. The next window retries." -f $code, $attempts, $MaxAttempts)
}

Get-ChildItem $logDir -Filter "weekly-scrape-*.log" |
    Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-60) } |
    Remove-Item -Force -ErrorAction SilentlyContinue
exit $code
