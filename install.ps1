# PROJECT SNOW - Windows installer.  Creates .venv in this folder; nothing is installed system-wide.
param([switch]$Gpu, [switch]$SkipTests)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Find-Python {
    foreach ($v in '3.13', '3.12', '3.11') {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            & py "-$v" -c "import sys; assert sys.maxsize > 2**32" 2>$null
            if ($LASTEXITCODE -eq 0) { return @('py', "-$v") }
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        & python -c "import sys; assert (3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32" 2>$null
        if ($LASTEXITCODE -eq 0) { return @('python') }
    }
    return $null
}

function Run([string]$What, [scriptblock]$Cmd) {
    Write-Host "== $What"
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)." }
}

$ErrorActionPreference = 'Continue'      # native tools may write to stderr
$py = @(Find-Python)
if (-not $py[0]) {
    Write-Host 'Python 3.11, 3.12 or 3.13 (64-bit) was not found.' -ForegroundColor Red
    Write-Host 'Install it from https://www.python.org/downloads/windows/ and run install.bat again.'
    exit 1
}
$exe = $py[0]; $pre = @($py | Select-Object -Skip 1)
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
try {
    if (-not (Test-Path -LiteralPath $venv)) { Run 'Creating the virtual environment' { & $exe @pre -m venv .venv } }
    Run 'Updating pip' { & $venv -m pip install --quiet --upgrade pip }
    Run 'Installing packages (needs internet, about 200 MB)' { & $venv -m pip install -r requirements.txt }
    if ($Gpu) { Run 'Installing CuPy for NVIDIA CUDA 12' { & $venv -m pip install 'cupy-cuda12x>=13' } }
    Run 'Detecting hardware' { & $venv -m snowlab info }
    if (-not $SkipTests) { Run 'Running the automated tests (a few minutes the first time)' { & $venv -m pytest } }
} catch {
    Write-Host $_ -ForegroundColor Red
    exit 1
}
Write-Host ''
Write-Host 'Installation complete. Double-click start.bat to open the dashboard. No internet is needed from now on.' -ForegroundColor Green
exit 0
