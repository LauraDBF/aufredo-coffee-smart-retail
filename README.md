# ☕ Aufredo Coffee — Smart Retail & Operations Copilot

O objetivo deste projeto é fornecer um MVP robusto para auxiliar nas operações da cafeteria **Aufredo**. A solução engloba previsão de vendas, gestão inteligente de estoque, alertas automatizados e governança de modelos de IA, tudo orquestrado por uma interface web interativa.

## 🏗️ Arquitetura do Sistema

O projeto é atualmente um **monólito modular local**: páginas Streamlit separadas, processamento em `src/`, CSVs independentes, SQLite para execuções e arquivos para artefatos de modelos. Algumas fronteiras ainda são incompletas: páginas acessam banco/artefatos diretamente, e funções de estoque permanecem em `model_trainer.py`.

O repositório não implementa Airflow, MLflow Tracking, Grafana, Snowflake, PostgreSQL ou BigQuery. A arquitetura atual e uma proposta incremental de modularização estão no [diagrama de arquitetura](./docs/arquitetura.md).

## 📂 Estrutura do Projeto

    aufredo-coffee-smart-retail/
    │
    ├── app/                      # Interface Web (Streamlit)
    │   ├── components/           # Abas isoladas e modularizadas
    │   │   ├── home.py
    │   │   ├── tab_analise.py
    │   │   ├── tab_estoque.py
    │   │   ├── tab_escala.py
    │   │   ├── tab_laboratorio.py
    │   │   ├── tab_observabilidade.py
    │   │   ├── tab_previsao.py
    │   │   └── tab_tributario.py
    │   └── main.py               # Ponto de entrada e navegação da UI
    │
    ├── docs/
    │   └── arquitetura.md        # Fluxos atuais, alvo modular e roadmap
    ├── config/
    │   └── bootstrap.json        # Configurações iniciais
    │
    ├── data/
    │   ├── local_db/             # Banco de dados SQLite (DEV)
    │   │   └── model_observability.db
    │   └── raw/                  # Dados brutos (CSVs)
    │
    ├── models/
    │   └── registry/             # Governança de Modelos
    │       ├── prd/              # Modelo em Produção (production_model.pkl)
    │       └── old/              # Histórico de modelos antigos (para Rollback)
    │
    ├── src/                      # Core da Aplicação
    │   ├── models/               # Strategy Pattern para Modelos
    │   │   ├── base_model.py
    │   │   ├── linear_models.py
    │   │   ├── tree_models.py
    │   │   ├── lightgbm_model.py
    │   │   └── prophet_model.py
    │   ├── customer_analysis.py
    │   ├── data_loader.py        # Limpeza e Feature Engineering
    │   ├── model_registry.py     # Catálogo de modelos e hiperparâmetros
    │   ├── forecasting.py        # Features diárias, métricas e previsões recursivas
    │   ├── model_trainer.py      # Treino, validação temporal e ciclo de vida
    │   ├── observability_db.py   # SQLite de execuções e promoções
    │   ├── model_diagnostics.py  # Recomendações com base nas métricas
    │   └── sales_analytics.py    # Perfil de dias de pico e vendas
    │
    ├── .gitignore                # Arquivos ignorados (venv, __pycache__, .db, .pkl)
    ├── build_local.sh            # Script de setup automatizado
    ├── requirements.txt          # Dependências fixadas
    └── README.md

## 🚀 Como Executar

### ✅ Pré-requisitos
- Python 3.11+ instalado
- Arquivos `data/index_1.csv` e `data/index_2.csv` presentes

### 1️⃣ Setup Automatizado (Primeira Execução)

Execute o script de build local. Ele criará o ambiente virtual, instalará as dependências, criará as tabelas no banco SQLite e rodará a suíte de testes.

#### 📍 Windows (PowerShell):
```bash
python build_local.py
```

#### 📍 Linux/macOS (Bash):
```bash
chmod +x build_local.sh
python build_local.py  # ou ./build_local.sh
```

**O que o build faz:**
- ✅ Cria ambiente virtual em `.venv/`
- ✅ Instala dependências do `requirements.txt`
- ✅ Cria banco de dados SQLite `data/local_db/coffee_sales.db`
- ✅ Carrega dados de `index_1.csv` e `index_2.csv`
- ✅ Executa testes automatizados (pytest)

### 2️⃣ Executar a Aplicação Web

Depois que o build terminar com sucesso, **inicie a aplicação com:**

#### 📍 Windows (PowerShell):
```bash
python run_app.py
```

#### 📍 Linux/macOS (Bash):
```bash
python run_app.py
# Ou manualmente:
source .venv/bin/activate
streamlit run app/main.py
```

**A interface abrirá em:**
- **Local:** http://localhost:8502
- **Network:** http://192.168.0.XXX:8502 (para acesso de outras máquinas)

---

### 🔧 Execução Manual (sem o script wrapper)

Se preferir ativar o ambiente manualmente:

#### 📍 Windows (PowerShell):
```bash
.\.venv\Scripts\Activate.ps1
python -m streamlit run app/main.py
```

#### 📍 Linux/macOS (Bash):
```bash
source .venv/bin/activate
streamlit run app/main.py
```

---

### 🧪 Executar Testes

```bash
# Com o venv ativado:
pytest tests/ -v

# Ou usando o Python do venv diretamente:
.\.venv\Scripts\python.exe -m pytest tests/ -v  # Windows
.venv/bin/python -m pytest tests/ -v            # Linux/macOS
```

---

### 📋 Arquivos Importantes

| Arquivo | Propósito |
|---------|-----------|
| `build_local.py` | Script Python para build (Windows/Linux/macOS) |
| `build_local.sh` | Script PowerShell para build (Windows) |
| `run_app.py` | Script para executar a aplicação (recomendado) |
| `run_app.ps1` | Script PowerShell para executar a aplicação |
| `requirements.txt` | Lista de dependências Python |
| `app/main.py` | Aplicação principal Streamlit |
| `.venv/` | Ambiente virtual (criado automaticamente) |
| `data/local_db/coffee_sales.db` | Banco de dados SQLite |

---

### ⚠️ Troubleshooting

| Erro | Solução |
|------|---------|
| `streamlit: comando não encontrado` | Use `python run_app.py` em vez de `streamlit run app/main.py` |
| `Ambiente virtual não encontrado` | Execute `python build_local.py` primeiro |
| `Erro ao carregar dados` | Verifique se `data/index_1.csv` e `data/index_2.csv` existem |
| `Testes falharam` | Remova `.venv` e execute `python build_local.py` novamente |
| `Porta 8502 já em uso` | Mude para outra porta: `streamlit run app/main.py --server.port=8503` |

---

### 📚 Documentação Adicional

Para mais detalhes, consulte:
- [QUICKSTART.md](./QUICKSTART.md) - Guia rápido de início
- [CORRECTIONS.md](./CORRECTIONS.md) - Histórico de correções implementadas
- [docs/arquitetura.md](./docs/arquitetura.md) - Arquitetura do sistema

## 🧪 O Fluxo de Trabalho (MLOps)

O grande diferencial deste projeto é o ciclo de vida do modelo, gerenciado diretamente pela interface:

1. **Laboratório**: O usuário seleciona uma fonte separada e compara baselines (média geral, média por dia da semana, dia anterior e sazonal de 7 dias), modelos lineares, Random Forest, Gradient Boosting, XGBoost, LightGBM ou Prophet. A comparação usa três janelas temporais expansivas de 30 dias observados válidos; o holdout final de 30 observações válidas é reservado. A métrica padrão de ranking é WAPE.
2. **Observabilidade**: O histórico registra fonte, versão de features, métricas e artefato do candidato. A promoção carrega o artefato associado à execução selecionada; rollback restaura em conjunto o modelo e seus metadados.
3. **Previsão**: A aba carrega o modelo diário promovido, verifica sua fonte e versão de features, apresenta o backtest no holdout registrado e gera previsões recursivas de 7 e 30 dias. Quando disponíveis, os resíduos das três validações temporais delimitam uma faixa empírica nominal de 80%; a cobertura real é medida no holdout e a faixa não antecipa a ocorrência de picos.
4. **Análise**: A aba compara os dias no percentil superior de faturamento com os demais dias observados, incluindo transações e ticket médio; dias sem registros continuam desconhecidos e não são considerados dias de venda zero.

### Contrato e limites dos dados

- `index_1.csv` e `index_2.csv` são mantidos como fontes separadas. Não some os dados entre os arquivos até confirmar compatibilidade de produto, período, origem e definição das colunas; `index_2.csv` não tem identificador de cartão.
- Dias sem registros são desconhecidos, não dias com vendas iguais a zero. Os lags usam dias de calendário, e linhas com features incompletas são excluídas do treinamento.
- Não presumimos país, feriados ou datas de pagamento: essas features só devem ser adicionadas quando a localização e o calendário comercial forem confirmados.
- O treinamento diário exige pelo menos 150 linhas válidas após a construção das features. O treinamento horário permanece desativado até ser fornecido um calendário de funcionamento confiável.
- A previsão operacional é bloqueada quando a última observação tem mais de 30 dias; arquivos históricos ainda permitem backtest, mas não justificam uma projeção apresentada como atual.
- A previsão de demanda atual é de faturamento em dinheiro, não de quantidade de itens. Os painéis de estoque, escala e tributos exibem cenários ou estimativas, não decisões automatizadas derivadas de um modelo de unidades.
- Modelos criados antes da versão atual de features precisam ser treinados e promovidos novamente antes de serem usados.

## 🛠️ Governança e Boas Práticas

- **Modularização parcial**: as telas são separadas e parte das regras está em `src/`, mas ainda há acesso direto a SQLite/artefatos em componentes Streamlit. A separação em serviços e repositórios está descrita no [roadmap de arquitetura](./docs/arquitetura.md).
- **Strategy Pattern**: Os modelos são isolados em arquivos individuais (`src/models/`), o que permite adicionar novos algoritmos sem quebrar a página inteira (resiliência).
- **Tratamento de Exceções**: O carregamento do modelo é blindado. Se o `.pkl` estiver corrompido, a UI avisa o usuário e não quebra.
- **Testes**: Execute `pytest` para validar features temporais, métricas e o ciclo de promoção/backtest dos modelos.

## 💡 Próximos Passos (Roadmap)

O roadmap priorizado, com as dependências entre dados, modularização, análises e operação, está no [documento de arquitetura](./docs/arquitetura.md). A prioridade imediata é atualizar e validar as fontes CSV e alinhar o ambiente instalado com as versões fixadas antes de investir em automação ou infraestrutura de nuvem.

---
*Este projeto é uma iniciativa inovadora para otimizar as operações da cafeteria Aufredo, unindo engenharia de dados e inteligência artificial.*

Desenvolvido por: Laura Fontenele 🦊