#!/bin/bash

# =================================================================
# Script de Build e Setup Local - Aufredo Coffee Smart Retail
# =================================================================
# Este script automatiza:
# 1. Criação do ambiente virtual
# 2. Instalação de dependências fixadas (P0.1)
# 3. Carga dos CSVs para o banco coffee_sales.db (na pasta correta)
# 4. Execução dos testes de validação (P1.4)
# =================================================================

set -e # Aborta o script se qualquer comando falhar

# Cores para o terminal
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # Sem cor

echo -e "${YELLOW}====================================================${NC}"
echo -e "${YELLOW} ☕ Iniciando Build Local: Aufredo Coffee Smart Retail ${NC}"
echo -e "${YELLOW}====================================================${NC}"

# 1. Verifica se o Python está instalado
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Erro: python3 não encontrado. Instale o Python antes de continuar.${NC}"
    exit 1
fi

# 2. Cria e ativa o ambiente virtual
echo -e "\n${GREEN}[1/5] Criando e ativando ambiente virtual...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
else
    echo -e "Ambiente virtual já existe. Pulando criação."
fi

# Ativa o venv
source venv/bin/activate

# 3. Atualiza o pip e instala dependências
echo -e "\n${GREEN}[2/5] Atualizando pip e instalando dependências (requirements.txt)...${NC}"
pip install --upgrade pip
pip install -r requirements.txt

# 4. Inicializa o banco de dados carregando os CSVs (Na pasta correta!)
echo -e "\n${GREEN}[3/5] Criando banco coffee_sales.db em data/local_db e carregando dados...${NC}"
python -c "
import os
import sqlite3
import sys

# 1. Garante que a pasta data/local_db existe (onde o banco deve ficar)
os.makedirs('data/local_db', exist_ok=True)

# 2. Define o caminho exato do banco de vendas
db_path = 'data/local_db/coffee_sales.db'

try:
    from src.data_loader import load_real_data
    
    # 3. Conecta ao banco (cria se não existir)
    conn = sqlite3.connect(db_path)
    
    print('⏳ Carregando index_1.csv...')
    df1 = load_real_data('index_1')
    if not df1.empty:
        df1.to_sql('vendas_index_1', conn, if_exists='replace', index=False)
        print('✅ index_1 carregado!')
    
    print('⏳ Carregando index_2.csv...')
    df2 = load_real_data('index_2')
    if not df2.empty:
        df2.to_sql('vendas_index_2', conn, if_exists='replace', index=False)
        print('✅ index_2 carregado!')
    
    conn.close()
    print(f'✅ Banco de dados criado e populado em: {db_path}')
except Exception as e:
    print(f'❌ Erro ao carregar dados: {e}')
    sys.exit(1)
"

# 5. Executa os testes automatizados
echo -e "\n${GREEN}[4/5] Executando testes automatizados (pytest)...${NC}"
if pytest tests/ -v; then
    echo -e "${GREEN}✅ Todos os testes passaram com sucesso!${NC}"
else
    echo -e "${RED}❌ Atenção: Alguns testes falharam. Verifique o log acima antes de rodar a aplicação.${NC}"
fi

# 6. Finalização
echo -e "\n${GREEN}[5/5] Build concluído!${NC}"
echo -e "===================================================="
echo -e "Para iniciar a aplicação web, execute:"
echo -e "${YELLOW}  source venv/bin/activate${NC}"
echo -e "${YELLOW}  streamlit run app/main.py${NC}"
echo -e "===================================================="
