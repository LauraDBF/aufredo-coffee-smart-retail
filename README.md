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

### 1. Setup Automatizado (Recomendado)

Execute o script de build local. Ele criará o ambiente virtual, instalará as dependências, criará as tabelas no banco SQLite e rodará a suíte de testes.
    ```bash
    python build_local.py
    ´´´
#Para Mac ou Linux (opcional, via terminal):
    chmod +x build_local.sh
    ./build_local.sh

### 2. Executando a Aplicação Web

Inicie o dashboard Streamlit:

    streamlit run app/main.py

A interface abrirá no seu navegador padrão (geralmente http://localhost:8501).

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