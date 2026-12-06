# PowerShell launcher script for the Super El Niño Streamlit Application
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $scriptPath

$pythonPath = "C:\Users\CKT\AppData\Local\Programs\Python\Python311\python.exe"
if (-not (Test-Path $pythonPath)) {
    $pythonPath = "python"
}

Write-Host "Launching Super El Nino Agro-Water ML Streamlit Dashboard..." -ForegroundColor Cyan
& $pythonPath -m streamlit run "$scriptPath\app.py"
