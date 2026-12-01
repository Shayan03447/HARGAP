# Stops the campaign and every child process (venv launcher + interpreter + current run).
# Completed runs are kept in RESULTS/runs.jsonl; restarting run_campaign.py resumes.
$pidFile = Join-Path $PSScriptRoot "..\RESULTS\logs\campaign.pid"
$campaignPid = [int](Get-Content $pidFile)
taskkill /PID $campaignPid /T /F
