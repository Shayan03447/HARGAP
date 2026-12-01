# Power guard for the campaign on a laptop.
# Every 60 s: if on battery at or below the threshold, stop the campaign cleanly
# (completed runs are kept); when AC power returns, relaunch it (it resumes).
# Exits when the campaign log says "Campaign finished".
param([int]$StopAtPercent = 25)

$root = Split-Path -Parent $PSScriptRoot
$log = Join-Path $root "RESULTS\logs\power_guard.log"
$pidFile = Join-Path $root "RESULTS\logs\campaign.pid"
$campaignLog = Join-Path $root "RESULTS\logs\campaign.log"
$python = Join-Path $root ".venv-gpu\Scripts\python.exe"
Add-Type -AssemblyName System.Windows.Forms

function Write-GuardLog($msg) { "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg | Add-Content -Path $log }
function Test-Campaign {
    if (-not (Test-Path $pidFile)) { return $false }
    $p = [int](Get-Content $pidFile)
    return [bool](Get-Process -Id $p -ErrorAction SilentlyContinue)
}

$stoppedByGuard = $false
Write-GuardLog "guard started (stop at <= $StopAtPercent% on battery)"
while ($true) {
    if ((Test-Path $campaignLog) -and (Select-String -Path $campaignLog -Pattern "Campaign finished" -Quiet)) {
        Write-GuardLog "campaign finished; guard exiting"; break
    }
    $ps = [System.Windows.Forms.SystemInformation]::PowerStatus
    $pct = [math]::Round($ps.BatteryLifePercent * 100)
    $online = ($ps.PowerLineStatus -eq "Online")
    if (-not $online -and $pct -le $StopAtPercent -and (Test-Campaign)) {
        Write-GuardLog "on battery at $pct% -> stopping campaign"
        & (Join-Path $PSScriptRoot "stop_campaign.ps1") | Out-Null
        $stoppedByGuard = $true
    }
    elseif ($online -and $stoppedByGuard -and -not (Test-Campaign)) {
        Write-GuardLog "AC power back at $pct% -> restarting campaign"
        $p = Start-Process -FilePath $python -ArgumentList "scripts/run_campaign.py" -WorkingDirectory $root `
            -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "RESULTS\logs\campaign_stdout.log") `
            -RedirectStandardError (Join-Path $root "RESULTS\logs\campaign_stderr.log") -PassThru
        $p.Id | Out-File -Encoding ascii $pidFile
        $stoppedByGuard = $false
    }
    Start-Sleep -Seconds 60
}
