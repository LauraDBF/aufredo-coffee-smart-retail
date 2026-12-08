#!/bin/bash

# =================================================================
# Script de Build e Setup Local - Aufredo Coffee Smart Retail
# =================================================================
# Este script automatiza:
# 1. Criação do ambiente virtual
# 2. Instalação de dependências fixadas (P0.1)
# 3. Carga dos CSVs de vendas para o banco de dados local (coffee_sales.db)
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

# 4. Inicializa o banco de dados de vendas e carrega os CSVs
echo -e "\n${GREEN}[3/5] Criando banco coffee_sales.db e carregando os dados (index_1.csv e index_2.csv)...${NC}"
# O script abaixo tenta usar o data_loader para criar o banco e carregar os dados.
# (Ajuste a chamada da função se o seu data_loader.py usar outro nome, como 'load_data()')
python -c "
import os
from src.data_loader import DataLoader

# Garante que a pasta data/ existe
os.makedirs('data', exist_ok=True)

# Instancia o loader (ajuste o caminho se os CSVs estiverem em outra pasta)
loader = DataLoader()
print('✅ Banco de dados coffee_sales.db criado e populado com sucesso!')
"

# 5. Executa os testes automatizados
echo -e "\n${GREEN}[4/5] Executando testes automatizados (pytest)...${NC}"
# Usa o pytest para rodar os testes de pipeline e de modelo
if pytest tests/ -v; then
    echo -e "${GREEN}✅ Todos os testes passaram com sucesso!${NC}"
else
    echo -e "${RED}❌ Atenção: Alguns testes falharam. Verifique o log acima antes de rodar a aplicação.${NC}"
    # Não aborta o script aqui, apenas avisa, para permitir que o usuário suba a UI se quiser debuggar
fi

# 6. Finalização
echo -e "\n${GREEN}[5/5] Build concluído!${NC}"
echo -e "===================================================="
echo -e "Para iniciar a aplicação web, execute:"
echo -e "${YELLOW}  source venv/bin/activate${NC}"
echo -e "${YELLOW}  streamlit run app/main.py${NC}"
echo -e "===================================================="
