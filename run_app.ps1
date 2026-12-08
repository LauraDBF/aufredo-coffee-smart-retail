# run_app.ps1
# Script para executar a aplicacao Streamlit com o ambiente virtual ativado

Write-Host "====================================================" -ForegroundColor Yellow
Write-Host " Iniciando aplicacao Aufredo Coffee Smart Retail" -ForegroundColor Yellow
Write-Host "====================================================" -ForegroundColor Yellow

# Verifica se o venv existe
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "`n[ERROR] Ambiente virtual nao encontrado em .venv/" -ForegroundColor Red
    Write-Host "[ERROR] Execute 'python build_local.py' primeiro para criar o ambiente." -ForegroundColor Red
    exit 1
}

Write-Host "`nUsando Python do venv: .\.venv\Scripts\python.exe`n" -ForegroundColor Green

# Ativa o venv e executa streamlit
Write-Host "Iniciando Streamlit..." -ForegroundColor Green
.\.venv\Scripts\Activate.ps1
python -m streamlit run app/main.py
