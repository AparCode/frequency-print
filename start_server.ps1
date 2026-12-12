param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

# Use the first available interpreter: an active conda environment,
# a local virtual environment (venv or .venv), or python on PATH.
$candidates = @()
if ($env:CONDA_PREFIX) {
    $candidates += (Join-Path $env:CONDA_PREFIX "python.exe")
}
$candidates += (Join-Path $projectRoot "venv/Scripts/python.exe")
$candidates += (Join-Path $projectRoot ".venv/Scripts/python.exe")

$pythonExe = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $pythonExe) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        $pythonExe = $pythonCmd.Source
    }
}
if (-not $pythonExe) {
    throw "No Python runtime found. Activate a conda environment, create venv/ or .venv/, or put python on PATH."
}

Write-Host "Starting server with: $pythonExe"
& $pythonExe -m uvicorn app:app --host $BindHost --port $Port --reload
