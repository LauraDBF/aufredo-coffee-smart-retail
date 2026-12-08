 # Arquitetura atual e evolução proposta

## Resumo

O produto é hoje um **monólito modular local**: uma aplicação Streamlit, dois CSVs independentes, um banco SQLite de observabilidade e artefatos de modelo em arquivos. As páginas estão separadas, mas algumas ainda acessam diretamente o banco ou os arquivos de modelo. Portanto, a arquitetura tem modularização parcial; ainda não é uma Clean Architecture completa nem uma plataforma distribuída.

As setas contínuas representam fluxos existentes. O segundo diagrama é uma proposta de evolução, não descreve código já implementado.

## 1. Fluxos implementados

### Análise e modelagem

```mermaid
flowchart TB
    CSV1["data/raw/index_1.csv"]
    CSV2["data/raw/index_2.csv<br/>mantido separado"]
    Loader["src/data_loader.py<br/>validação e normalização"]

    subgraph UI["app/main.py — navegação Streamlit"]
        Main["main.py<br/>navegação e estado do modelo"]
        Home["Home"]
        Analysis["Análise"]
        Lab["Laboratório"]
        Forecast["Previsão"]
        Inventory["Estoque"]
        Staffing["Escala"]
        Observability["Observabilidade"]
        Tax["Tributário"]
    end

    Customer["src/customer_analysis.py"]
    Sales["src/sales_analytics.py"]
    Registry["src/model_registry.py<br/>catálogo de algoritmos"]
    Wrappers["src/models/*<br/>baselines, lineares, árvores, Prophet"]
    Trainer["src/model_trainer.py<br/>treino, comparação e ciclo de vida"]
    ForecastCore["src/forecasting.py<br/>features, cortes, métricas e intervalos"]
    Diagnostics["src/model_diagnostics.py"]

    RunsDB[("data/local_db/model_observability.db<br/>execuções e promoções")]
    Candidates["models/registry/candidates<br/>artefatos candidatos"]
    Production["models/registry/prd<br/>modelo .pkl + metadados JSON"]
    Archive["models/registry/old<br/>rollback"]

    CSV1 --> Loader
    CSV2 --> Loader
    Main --> Home
    Main --> Analysis
    Main --> Lab
    Main --> Forecast
    Main --> Inventory
    Main --> Staffing
    Main --> Observability
    Main --> Tax
    Main --> Production
    Loader --> Home
    Loader --> Analysis
    Loader --> Lab
    Loader --> Forecast
    Home --> Customer
    Analysis --> Sales
    Lab --> Registry
    Lab --> Trainer
    Lab --> Diagnostics
    Registry --> Wrappers
    Trainer --> Registry
    Trainer --> ForecastCore
    Trainer --> RunsDB
    Trainer --> Candidates
    Observability --> Trainer
    Observability -. acesso direto atual .-> RunsDB
    Trainer --> Production
    Trainer --> Archive
    Forecast --> ForecastCore
    Forecast --> Production
```

### Previsão e painéis operacionais

```mermaid
flowchart LR
    Source["CSV da fonte registrada"]
    Loader["src/data_loader.py"]
    ForecastUI["app/components/tab_previsao.py"]
    Artifact["Modelo promovido<br/>e production_metadata.json"]
    Backtest["src/model_trainer.py<br/>holdout temporal reservado"]
    Recursive["src/forecasting.py<br/>previsão recursiva"]
    Session["st.session_state<br/>previsão de 30 dias e ticket médio"]
    Staff["app/components/tab_escala.py"]
    Fiscal["app/components/tab_tributario.py"]
    Stock["app/components/tab_estoque.py"]
    StockHelpers["BOM e cálculos de estoque<br/>hoje em src/model_trainer.py"]

    Source --> Loader
    Loader --> ForecastUI
    Artifact --> ForecastUI
    ForecastUI --> Backtest
    ForecastUI --> Recursive
    ForecastUI --> Session
    Session --> Staff
    Session --> Fiscal
    Stock --> StockHelpers
```

O Laboratório compara modelos em três janelas temporais e reserva um holdout final. Quando o modelo foi treinado com os resíduos de validação, a Previsão mostra a faixa empírica nominal de 80% e mede sua cobertura no holdout. Essa faixa descreve incerteza observada; não prevê a data de eventos ou picos.

### Acoplamentos atuais que o próximo desenho deve resolver

- `app/main.py` e `tab_previsao.py` carregam artefatos de produção em pontos diferentes; o acesso deve ficar centralizado.
- A tela de Observabilidade conhece o caminho e o esquema do SQLite.
- A tela de Estoque importa BOM e funções de um módulo de treino de modelos.
- Escala e Tributário dependem de valores transitórios em `st.session_state`; isso funciona na sessão do Streamlit, mas não é um contrato persistente de previsão.

### Análises que o produto apresenta

| Tela | Análise atual | Limite importante |
|---|---|---|
| Home | Indicadores gerais e hábitos dos clientes identificados por cartão | A análise de clientes depende da coluna `card`; `index_2.csv` não tem esse identificador |
| Análise | Dia/horário, evolução mensal dos produtos, horário de pico por mês e comparação de dias P90+ com os demais | Dias sem registros não são tratados como dias de venda zero |
| Laboratório | Comparação temporal de baselines e modelos, parâmetros e recomendações | Mais complexidade não garante melhor desempenho; os baselines continuam como referência |
| Previsão | Backtest, métricas, previsões recursivas e faixa empírica, quando disponível | Bloqueia projeção operacional se a fonte estiver desatualizada |
| Estoque | Simulação manual de mix, consumo de insumos e ponto de pedido | Não prevê unidades por produto; depende de hipóteses e de uma BOM parcial |
| Escala | Estimativa de equipe a partir da previsão e de capacidade informada | Não substitui escala real sem horários e produtividade observados |
| Tributário | Comparação de cenários com alíquotas e custos informados | Simulação; não é apuração fiscal oficial |
| Observabilidade | Histórico de treino, promoção e rollback | Ainda não monitora drift em tempo real |

## 2. O que o desenho inicial representava como futuro

O código atual **não implementa** Airflow, MLflow Tracking, Grafana, Snowflake, PostgreSQL ou BigQuery. O identificador de execução MLflow pode ser armazenado, mas não há integração ativa de tracking. O fluxo funcional é local: CSV, SQLite e arquivos de modelo.

Esses serviços só devem aparecer no desenho como opções futuras, condicionadas a uma necessidade real de agendamento, colaboração, escala ou disponibilidade. Não são pré-requisitos para evoluir este MVP.

## 3. Arquitetura alvo incremental

O próximo passo recomendado é manter um monólito modular e separar responsabilidades dentro do processo, sem introduzir microserviços ou infraestrutura de nuvem prematuramente.

```mermaid
flowchart TB
    Pages["app/components/*<br/>renderização e interação"]
    Services["src/services/* — proposta<br/>casos de uso: analisar, treinar,<br/>prever, simular operações"]
    Domain["src/domain/* — proposta<br/>regras puras de negócio e análise"]
    ModelCode["src/models/*<br/>wrappers e algoritmos"]
    DataPort["Contratos de acesso a dados/modelos<br/>proposta"]
    CSVAdapter["Adaptador CSV<br/>validar fontes e proveniência"]
    SQLiteAdapter["Repositório SQLite<br/>execuções e promoções"]
    ArtifactAdapter["Repositório de artefatos<br/>candidatos, produção e arquivo"]
    CSV["CSVs independentes"]
    SQLite[("SQLite local")]
    Files["Arquivos de modelos"]

    Pages --> Services
    Services --> Domain
    Services --> ModelCode
    Services --> DataPort
    CSVAdapter -. implementa .-> DataPort
    SQLiteAdapter -. implementa .-> DataPort
    ArtifactAdapter -. implementa .-> DataPort
    CSV --> CSVAdapter
    SQLiteAdapter --> SQLite
    ArtifactAdapter --> Files
```

### Limites sugeridos para os módulos

- **Interface (`app/`)**: widgets, apresentação, navegação e coleta de parâmetros; sem SQL, `joblib` ou regras de negócio.
- **Serviços (`src/services/`)**: orquestram os casos de uso chamados pelas telas e devolvem resultados tipados.
- **Análise e domínio (`src/domain/`)**: agregações, métricas, validações e cenários puros, testáveis sem Streamlit.
- **Forecasting (`src/forecasting/`)**: features, cortes temporais, avaliação, intervalos e serviço de previsão; manter `src/models/` como implementação dos algoritmos.
- **Operações (`src/operations/`)**: receitas/BOM, estoque, escala e cenários fiscais, sem dependência do treinador de modelos.
- **Persistência (`src/repositories/` ou adaptadores equivalentes)**: SQLite, leitura de CSV e armazenamento/versionamento de artefatos.

Esses nomes são uma direção, não uma exigência de criar todos os diretórios de uma vez. Extrair apenas quando houver uma fronteira que possa ser testada e que reduza acoplamento.

## 4. Próximos passos priorizados

### P0 — tornar os resultados atuais confiáveis

1. Atualizar os CSVs com dados recentes. A previsão operacional depende da frescura da fonte; dados antigos continuam úteis para análise histórica, não para decisões atuais.
2. Alinhar a versão fixada do Streamlit em `requirements.txt` com a versão testada. A interface foi validada no ambiente Streamlit 1.68.0, enquanto o requisito está fixado em 1.29.0.
3. Manter `index_1.csv` e `index_2.csv` separados até confirmar que origem, período, esquema e significado dos campos são compatíveis.

### P1 — reduzir o acoplamento sem reescrever o produto

1. Extrair BOM e cálculos de estoque de `src/model_trainer.py` para um módulo de operações.
2. Centralizar carregamento de modelo, promoção, rollback e acesso SQLite atrás de funções/repositórios em `src/`; remover acesso direto a `.pkl` e SQL das páginas Streamlit.
3. Criar um serviço de previsão que devolva um resultado com contrato estável — previsões, métricas, intervalo, fonte e data de corte — em vez de várias chaves soltas em `st.session_state`.
4. Preservar cada extração com testes unitários de domínio e testes do fluxo da tela; evitar uma migração estrutural em massa.

### P2 — aprofundar Ciência de Dados usando os CSVs disponíveis

1. Avaliar contagem diária de transações, mix de produtos, meio de pagamento e hora como **alvos ou agregações históricas** em validação temporal.
2. Nunca alimentar a previsão de um dia com transações, produtos ou meios de pagamento observados naquele mesmo dia futuro; isso seria vazamento de informação.
3. Comparar previsão de faturamento com previsão de unidades por produto. A segunda pode apoiar estoque, mas só depois de medir a cobertura e a estabilidade por produto; o histórico atual pode ser curto para alguns itens.
4. Detalhar erros e cobertura do intervalo por janela, horizonte e faixa de faturamento. Tratar picos inesperados como risco, não como datas que o modelo consegue antecipar sem sinais prévios.

### P3 — habilitar decisões operacionais com dados de negócio

- Estoque: receitas completas, unidades por item, saldo atual e histórico de reposição/lead time.
- Escala: calendário de abertura, turnos reais, horas trabalhadas e capacidade observada.
- Tributário: regime, jurisdição e parâmetros validados por profissional contábil.

Sem esses dados, manter os painéis como simulações explícitas; não automatizar recomendações de compra, escala ou tributos.

### P4 — produção e monitoramento, quando houver necessidade

Somente depois de dados atualizados, validação estável e critérios de aceite definidos: automatizar ingestão/treino, versionar dados e artefatos, monitorar erro e cobertura em produção, e avaliar banco/cloud ou ferramentas como MLflow. Grafana e orquestração também dependem de uma operação que realmente precise desses serviços.
