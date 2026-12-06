# ☕ Aufredo Coffee — Smart Retail & Operations Copilot

O objetivo deste projeto é fornecer um MVP robusto para auxiliar nas operações da cafeteria **Aufredo**. A solução engloba previsão de vendas, gestão inteligente de estoque, alertas automatizados e governança de modelos de IA, tudo orquestrado por uma interface web interativa.

## 🏗️ Arquitetura do Sistema

A arquitetura foi desenhada para ser modular e resiliente, separando a ingestão, o processamento de dados (ETL), a modelagem e a governança de modelos (MLOps).

O fluxo de dados segue as seguintes etapas:

1. **Fonte**: Dados brutos em CSV (`data/raw/index_1.csv`).
2. **Ingestão**: Scripts Python (`src/data_loader.py`) realizam a limpeza e feature engineering.
3. **Armazenamento**:
    * _DEV_: Banco SQLite local (`data/local_db/model_observability.db`).
    * _PRD_: Preparado para escalar para PostgreSQL/BigQuery.
4. **Processamento**: O pipeline (`src/model_trainer.py`) treina múltiplos modelos usando o **Strategy Pattern** e calcula métricas avançadas (R², MAPE, F1-Score de direção).
5. **Governança (MLOps)**: O sistema possui um registro de modelos (`models/registry/`) com pastas `prd/` (produção) e `old/` (histórico). A aba de **Observabilidade** permite fazer promoção e rollback visual de modelos.
6. **Consumo**: Dashboard interativo em Streamlit (`app/main.py`) com 7 abas operacionais.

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
    │   ├── model_trainer.py      # Orquestrador de treino (Múltiplos Splits)
    │   ├── observability_db.py   # Gestão do banco de dados de métricas
    │   └── pipeline.py           # (Opcional: scripts de orquestração)
    │
    ├── .gitignore                # Arquivos ignorados (venv, __pycache__, .db, .pkl)
    ├── build_local.sh            # Script de setup automatizado
    ├── requirements.txt          # Dependências fixadas
    └── README.md

## 🚀 Como Executar

### 1. Setup Automatizado (Recomendado)

Execute o script de build local. Ele criará o ambiente virtual, instalará as dependências, criará as tabelas no banco SQLite e rodará a suíte de testes.

    chmod +x build_local.sh
    ./build_local.sh

### 2. Executando a Aplicação Web

Inicie o dashboard Streamlit:

    streamlit run app/main.py

A interface abrirá no seu navegador padrão (geralmente http://localhost:8501).

## 🧪 O Fluxo de Trabalho (MLOps)

O grande diferencial deste projeto é o ciclo de vida do modelo, gerenciado diretamente pela interface:

1. **Laboratório**: O usuário escolhe os modelos (XGBoost, Random Forest, LightGBM, etc.), ajusta os hiperparâmetros via sliders e clica em "Treinar". O sistema aplica **Validação Cruzada Temporal (Múltiplos Splits)** e gera um ranking com métricas de negócio (F1-Score, MAPE) e um gráfico comparativo de todos os modelos contra o Real.
2. **Observabilidade**: O usuário visualiza o histórico de treinos, incluindo tempo de treino e parâmetros exatos. Ele pode promover o modelo campeão para produção (o `.pkl` é movido para `prd/`) ou fazer **Rollback** para uma versão anterior (da pasta `old/`).
3. **Previsão**: A aba de Previsão carrega automaticamente o modelo que está em `prd/`. Ela exibe uma tarja azul indicando qual modelo está ativo e usa técnicas de **Recursive Forecasting** para prever os próximos 30 dias (incluindo os Lags de memória).

## 🛠️ Governança e Boas Práticas

- **Clean Architecture**: A UI (Streamlit) não acessa o banco de dados ou os arquivos `.pkl` diretamente. Ela consome funções puras dos pacotes `src/`.
- **Strategy Pattern**: Os modelos são isolados em arquivos individuais (`src/models/`), o que permite adicionar novos algoritmos sem quebrar a página inteira (resiliência).
- **Tratamento de Exceções**: O carregamento do modelo é blindado. Se o `.pkl` estiver corrompido, a UI avisa o usuário e não quebra.
- **Testes**: A suíte de testes (pytest) valida o pipeline de dados e o schema do modelo.

## 💡 Próximos Passos (Roadmap)

- [ ] Integração real da aba de Estoque com o ponto de pedido (Lead Time + Safety Stock).
- [ ] Deploy no Streamlit Community Cloud.
- [ ] Substituição do SQLite local por um banco em nuvem (Supabase/PostgreSQL) para persistência de dados no deploy.
- [ ] Implementação de GridSearch automático no Laboratório.

---
*Este projeto é uma iniciativa inovadora para otimizar as operações da cafeteria Aufredo, unindo engenharia de dados e inteligência artificial.*

Desenvolvido por: Laura Fontenele 🦊