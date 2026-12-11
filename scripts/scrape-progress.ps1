<#
.SYNOPSIS
  Live progress bar for a scrape running on this machine, drawn in a terminal window.

.DESCRIPTION
  The scheduled scrape runs hidden and writes logs\scrape-progress.json as it works
  (scripts\weekly-scrape.ps1 points SCRAPE_PROGRESS_FILE at it). This window reads that
  file and redraws a bar with the same numbers the admin dashboard shows: the current
  site/category step, the page, how many listings of the page are done, and the run's
  running totals.

  Keeping it a separate window is deliberate: closing this window never touches the
  scrape. Open it any time with:

    powershell -ExecutionPolicy Bypass -File scripts\scrape-progress.ps1

  It waits for a run to start and closes itself when the process that started it exits
  (-ParentPid) or after -TimeoutMinutes.

.PARAMETER Path
  Progress file to read. Defaults to logs\scrape-progress.json in the repo.

.PARAMETER ParentPid
  Process to follow; the window exits when that process is gone. weekly-scrape.ps1
  passes its own pid, so a retry keeps the same window alive.

.PARAMETER TimeoutMinutes
  Give up after this long, so a stray window cannot live forever.
#>
param(
    [string]$Path,
    [int]$ParentPid = 0,
    [int]$TimeoutMinutes = 240
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Path) { $Path = Join-Path $repo "logs\scrape-progress.json" }

try { $Host.UI.RawUI.WindowTitle = "Lagos Rent scrape - progress" } catch { }

$barWidth = 42
$deadline = (Get-Date).AddMinutes($TimeoutMinutes)
$drawn = $false

function Format-Elapsed([datetime]$from) {
    $span = (Get-Date) - $from
    if ($span.TotalHours -ge 1) { return ("{0:0}h {1:00}m" -f [math]::Floor($span.TotalHours), $span.Minutes) }
    return ("{0:0}m {1:00}s" -f [math]::Floor($span.TotalMinutes), $span.Seconds)
}

function Format-Time([string]$iso) {
    if (-not $iso) { return "?" }
    try { return ([datetime]::Parse($iso).ToLocalTime()).ToString("HH:mm:ss") } catch { return "?" }
}

function Write-Frame([string[]]$lines) {
    # Redraw in place: home the cursor and pad every line, so longer text from the
    # previous frame is wiped instead of leaving trails.
    if (-not $drawn) { try { Clear-Host } catch { }; $drawn = $true }
    try { [Console]::SetCursorPosition(0, 0) } catch { try { Clear-Host } catch { } }
    $width = 100
    try { if ([Console]::WindowWidth -gt 10) { $width = [Console]::WindowWidth - 1 } } catch { }
    foreach ($line in $lines) {
        if ($line.Length -gt $width) { $line = $line.Substring(0, $width) }
        [Console]::Write($line.PadRight($width) + "`n")
    }
}

while ((Get-Date) -lt $deadline) {
    if ($ParentPid -gt 0 -and -not (Get-Process -Id $ParentPid -ErrorAction SilentlyContinue)) {
        Start-Sleep -Seconds 5
        break
    }

    $progress = $null
    if (Test-Path $Path) {
        try { $progress = Get-Content $Path -Raw -ErrorAction Stop | ConvertFrom-Json } catch { $progress = $null }
    }

    if (-not $progress) {
        Write-Frame @(
            "Lagos Rent scrape - progress",
            "",
            "Waiting for a run to start...",
            "",
            "This window is only a viewer. The scrape runs in the background,",
            "and closing this window does not stop it."
        )
        Start-Sleep -Milliseconds 900
        continue
    }

    $phase = "$($progress.phase)"
    $steps = [int]$progress.total_steps
    $step = [int]$progress.step
    $pageNumber = [int]$progress.page_number
    $maxPages = [int]$progress.max_pages
    $pageDone = [int]$progress.page_done
    $pageTotal = [int]$progress.page_total

    $percent = 0
    if ($phase -eq "done") {
        $percent = 100
    } elseif ($steps -gt 0) {
        $fine = 0.0
        if ($pageTotal -gt 0) { $fine = [double]$pageDone / [double]$pageTotal }
        $pageFraction = 0.0
        if ($maxPages -gt 0) {
            $pageFraction = ([math]::Max(0, $pageNumber - 1) + $fine) / [double]$maxPages
            if ($pageFraction -gt 1) { $pageFraction = 1 }
        }
        $percent = [int]([math]::Min(100, (($step - 1 + $pageFraction) / [double]$steps) * 100))
    }

    $filled = [int][math]::Round($percent * $barWidth / 100)
    $bar = ("#" * $filled) + ("-" * ($barWidth - $filled))

    $counts = $progress.counts
    $saved = $progress.saved

    $elapsed = ""
    if ($progress.started_at) {
        try { $elapsed = Format-Elapsed ([datetime]::Parse($progress.started_at).ToLocalTime()) } catch { }
    }

    $stepLabel = "step {0}/{1}" -f $step, $steps
    $pageLabel = if ($maxPages -gt 0) { "page {0}/{1}" -f [math]::Max(1, $pageNumber), $maxPages } else { "preparing listings" }
    $listingLabel = if ($pageTotal -gt 0) {
        "listing {0}/{1} on this page" -f [math]::Min($pageDone, $pageTotal), $pageTotal
    } else {
        "reading the page"
    }

    Write-Frame @(
        ("Lagos Rent scrape - {0}   ({1}, {2} elapsed)" -f $phase.ToUpper(), $stepLabel, $elapsed),
        (("[{0}] {1,3}%   {2}" -f $bar, $percent, $pageLabel)),
        "",
        ("  {0} / {1}" -f $progress.site, $progress.category),
        ("  {0}" -f $listingLabel),
        "",
        ("  new {0}   kept {1}   already saved {2}   too old {3}" -f $counts.discovered, $counts.kept, $counts.already_have, $counts.too_old),
        ("  failed fetches {0}   failed pages {1}   pages saved {2}" -f $counts.fetch_failed, $counts.pages_failed, $saved.pages),
        "",
        ("  started {0}   last update {1}" -f (Format-Time $progress.started_at), (Format-Time $progress.heartbeat_at)),
        "",
        "  This window is only a viewer. Closing it does not stop the scrape."
    )

    if ($phase -in @("done", "failed", "stopped")) { Start-Sleep -Seconds 3 }
    Start-Sleep -Milliseconds 900
}
