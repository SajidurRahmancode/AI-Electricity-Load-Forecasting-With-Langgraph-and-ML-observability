param(
    [string]$EnvName = "flasking_py311",
    [string]$PythonTag = "-3.11",
    [string]$PreferredDrive = "Z:"
)

# Simple helper script to recreate the Python 3.11 venv and
# install project requirements using the pinned numeric stack.

function Get-SubstMappings {
    $map = @{}
    foreach ($line in (cmd /c subst)) {
        if ($line -match '^([A-Z]:)\\: => (.+)$') {
            $map[$matches[1]] = $matches[2]
        }
    }
    return $map
}

function Get-WorkingRoot {
    param(
        [string]$ProjectRoot,
        [string]$DriveLetter
    )

    $resolvedRoot = (Resolve-Path $ProjectRoot).Path

    # If path is short enough, no mapping is required.
    if ($resolvedRoot.Length -lt 120) {
        return $resolvedRoot
    }

    $mappings = Get-SubstMappings
    if ($mappings.ContainsKey($DriveLetter)) {
        if ($mappings[$DriveLetter] -eq $resolvedRoot) {
            return "$DriveLetter\\"
        }

        Write-Host "Warning: $DriveLetter is already mapped to a different path: $($mappings[$DriveLetter])" -ForegroundColor Yellow
        Write-Host "Continuing with long path may break scikit-learn imports." -ForegroundColor Yellow
        return $resolvedRoot
    }

    $existingDrive = Get-PSDrive -Name $DriveLetter.Substring(0, 1) -ErrorAction SilentlyContinue
    if ($existingDrive) {
        Write-Host "Warning: $DriveLetter already exists and cannot be used for SUBST." -ForegroundColor Yellow
        Write-Host "Continuing with long path may break scikit-learn imports." -ForegroundColor Yellow
        return $resolvedRoot
    }

    cmd /c "subst $DriveLetter `"$resolvedRoot`""
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Mapped $DriveLetter to project root to avoid Windows MAX_PATH issues." -ForegroundColor Cyan
        return "$DriveLetter\\"
    }

    Write-Host "Warning: Failed to create SUBST mapping. Continuing with long path." -ForegroundColor Yellow
    return $resolvedRoot
}

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Get-WorkingRoot -ProjectRoot $scriptRoot -DriveLetter $PreferredDrive
Set-Location $root

Write-Host "Project root: $root"
Write-Host "Target venv: $EnvName (Python $PythonTag)" -ForegroundColor Cyan

if (Test-Path .\$EnvName) {
    Write-Host "Environment '$EnvName' already exists. Rename or delete it manually if you want a clean rebuild." -ForegroundColor Yellow
    Write-Host "Example:" -ForegroundColor Yellow
    Write-Host "  Rename-Item .\$EnvName ${EnvName}_broken" -ForegroundColor Yellow
    exit 1
}

Write-Host "Creating virtual environment..." -ForegroundColor Cyan

# Use the Python launcher `py` so the correct 3.11 interpreter is selected.
& py $PythonTag -m venv $EnvName
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to create virtual environment." -ForegroundColor Red
    exit $LASTEXITCODE
}

$python = Join-Path $root "$EnvName\Scripts\python.exe"

Write-Host "Upgrading pip..." -ForegroundColor Cyan
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "pip upgrade failed." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "Installing requirements from requirements.txt..." -ForegroundColor Cyan
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "pip install -r requirements.txt failed." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "✅ Environment '$EnvName' created and dependencies installed." -ForegroundColor Green
Write-Host "To activate it in PowerShell:" -ForegroundColor Green
Write-Host "  . .\$EnvName\Scripts\Activate.ps1" -ForegroundColor Green
Write-Host "If sklearn import errors occur on long paths, run commands via a short drive (for example, Z:\$EnvName\Scripts\python.exe)." -ForegroundColor Yellow
