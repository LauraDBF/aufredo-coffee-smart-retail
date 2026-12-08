# build_local.ps1
$ErrorActionPreference = "Stop"

Write-Host "====================================================" -ForegroundColor Yellow
Write-Host " Iniciando Build Local: Aufredo Coffee Smart Retail " -ForegroundColor Yellow
Write-Host "====================================================" -ForegroundColor Yellow

# 1. Verifica Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Erro: python nao encontrado." -ForegroundColor Red
    exit 1
}

# 2. Cria e ativa o venv
Write-Host "`n[1/4] Criando e ativando ambiente virtual..." -ForegroundColor Green
if (-not (Test-Path ".venv")) {
    python -m venv .venv
} else {
    Write-Host "Ambiente virtual ja existe. Pulando criacao."
}
# No PowerShell a ativacao e diferente
.\.venv\Scripts\Activate.ps1

# 3. Atualiza pip e instala dependências
Write-Host "`n[2/4] Atualizando pip e instalando dependencias..." -ForegroundColor Green
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Carga dos CSVs para o banco
Write-Host "`n[3/4] Criando banco coffee_sales.db e carregando dados..." -ForegroundColor Green

# Cria o script Python inline em um arquivo temporário
$pyScript = @"
import os
import sqlite3
import sys

os.makedirs('data/local_db', exist_ok=True)
db_path = 'data/local_db/coffee_sales.db'

try:
    from src.data_loader import load_real_data
    conn = sqlite3.connect(db_path)
    
    print('[*] Carregando index_1.csv...')
    df1 = load_real_data('index_1')
    if not df1.empty:
        df1.to_sql('vendas_index_1', conn, if_exists='replace', index=False)
        print('[OK] index_1 carregado!')
    
    print('[*] Carregando index_2.csv...')
    df2 = load_real_data('index_2')
    if not df2.empty:
        df2.to_sql('vendas_index_2', conn, if_exists='replace', index=False)
        print('[OK] index_2 carregado!')
    
    conn.close()
    print('[OK] Banco de dados criado e populado com sucesso!')
except Exception as e:
    print(f'[ERROR] Erro ao carregar dados: {e}')
    sys.exit(1)
"@
$pyScript | Out-File -FilePath "temp_load_data.py" -Encoding utf8
python temp_load_data.py
Remove-Item "temp_load_data.py"

# 5. Executa testes
Write-Host "`n[4/4] Executando testes automatizados..." -ForegroundColor Green
pytest tests/ -v
if ($LASTEXITCODE -eq 0) {
    Write-Host "[OK] Todos os testes passaram com sucesso!" -ForegroundColor Green
} else {
    Write-Host "[WARNING] Atencao: Alguns testes falharam. Verifique o log." -ForegroundColor Red
}

# 6. Finalização
Write-Host "`n[DONE] Build concluido!" -ForegroundColor Green
Write-Host "====================================================" -ForegroundColor Green
Write-Host "Para iniciar a aplicacao web, execute:" -ForegroundColor Yellow
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host "  streamlit run app/main.py" -ForegroundColor Yellow
Write-Host "====================================================" -ForegroundColor Green