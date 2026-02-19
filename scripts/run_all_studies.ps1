param(
    [string]$PythonExe = ".\.venv_clean\Scripts\python.exe",
    [string]$Provider = "groq",
    [string]$Model = "llama-3.3-70b-versatile",
    [string]$PromptMode = "probes",
    [string]$OutputDir = "outputs\all_studies_70b"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

if (-not (Test-Path $OutputDir)) {
    New-Item -ItemType Directory -Path $OutputDir | Out-Null
}

$studyJson = & $PythonExe -c "import json; from src.eval.run import ALL_STUDY_CHOICES; print(json.dumps(ALL_STUDY_CHOICES))"
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($studyJson)) {
    throw "Failed to discover study names from src.eval.run"
}
$studies = $studyJson | ConvertFrom-Json

Write-Host "Running studies: $($studies -join ', ')"
Write-Host "Provider=$Provider Model=$Model PromptMode=$PromptMode"

foreach ($study in $studies) {
    $outPrefix = Join-Path $OutputDir $study
    Write-Host "=== Running $study ==="
    & $PythonExe -m src.eval.run `
        --study $study `
        --provider $Provider `
        --model $Model `
        --prompt-mode $PromptMode `
        --out_prefix $outPrefix
    if ($LASTEXITCODE -ne 0) {
        throw "Study failed: $study"
    }
}

Write-Host "All studies completed. Outputs are in $OutputDir"
