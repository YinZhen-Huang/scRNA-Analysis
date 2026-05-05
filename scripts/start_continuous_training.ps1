$ErrorActionPreference = "Continue"

$ProjectRoot = "C:\Users\14090\Documents\New project"
$Python = "C:\CONDA\python.exe"
$LogDir = Join-Path $ProjectRoot "scrna_studio_data\agent_training"
$LogFile = Join-Path $LogDir "startup_training.log"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location $ProjectRoot

function Write-TrainingLog {
    param([string]$Message)
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $LogFile -Value "[$stamp] $Message"
}

Write-TrainingLog "Startup resume check begins."

try {
    & $Python "$ProjectRoot\scripts\ensure_continuous_agent_training.py" --hours 8760 --samples-per-cycle 2400 2>&1 |
        ForEach-Object { Write-TrainingLog $_ }
}
catch {
    Write-TrainingLog "ensure_continuous_agent_training.py failed: $($_.Exception.Message)"
}

$watchdog = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -like "python*" -and
    $_.CommandLine -match "continuous_training_watchdog"
}

if (-not $watchdog) {
    Write-TrainingLog "Starting watchdog."
    Start-Process -FilePath $Python `
        -ArgumentList @("$ProjectRoot\scripts\continuous_training_watchdog.py", "--hours", "8760", "--interval-seconds", "300", "--samples-per-cycle", "2400") `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden
}
else {
    Write-TrainingLog "Watchdog already running."
}

Write-TrainingLog "Startup resume check finished."
