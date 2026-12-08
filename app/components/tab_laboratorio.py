import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.data_loader import load_real_data
from src.model_trainer import train_and_compare_models_daily
from src.model_registry import MODELOS_DISPONIVEIS
from src.forecasting import (
    MAX_FORECAST_STALENESS_DAYS,
    build_daily_training_data,
)
from src.model_diagnostics import build_improvement_recommendations

def render():
    st.header("🧪 Laboratório e Validação de Modelos")
    st.markdown("Treine, compare e selecione o melhor modelo para a cafeteria diretamente pela interface.")

    source = st.selectbox(
        "Fonte de dados (mantida separada)",
        options=["index_1", "index_2"],
        format_func=lambda value: f"{value}.csv",
    )
    df = load_real_data(source=source)
    if df.empty:
        st.warning("Sem dados.")
        return

    valid_days = len(build_daily_training_data(df))
    latest_date = pd.Timestamp(df["date"].max()).normalize()
    age_days = (pd.Timestamp.now().normalize() - latest_date).days
    if age_days > MAX_FORECAST_STALENESS_DAYS:
        st.warning(
            f"A fonte termina em {latest_date:%d/%m/%Y} ({age_days} dias atrás). "
            "O treino ainda permite comparar o desempenho histórico, mas não gera uma "
            "previsão operacional atual."
        )

    if source == "index_2":
        st.warning(
            f"index_2 tem {valid_days} dias com features válidas e permanece separado. "
            "A fonte atual é curta para validação robusta; ela será liberada para treino somente "
            "quando houver pelo menos 150 dias válidos."
        )

    st.divider()

    # --- CONFIGURAÇÃO DOS MODELOS ---
    st.subheader("⚙️ Configuração dos Modelos")
    
    st.info(
        "Treino diário. A opção horária foi desativada até existir um calendário operacional "
        "que diferencie fechamento de ausência de vendas."
    )
    st.caption(
        "Validação: três janelas temporais expansivas de 30 dias observados válidos; "
        "o holdout final de 30 dias válidos fica reservado."
    )
    
    st.markdown(
        "Todos os modelos começam selecionados para reduzir o risco de deixar um candidato "
        "promissor fora da comparação. Ajuste ou desmarque conforme necessário."
    )
    
    colunas = st.columns(3)
    col_idx = 0
    configs_finais = {}

    help_texts = {
        "n_estimators": "Número de árvores de decisão. Valores maiores (ex: 1000) previnem overfitting, mas deixam o treino mais lento.",
        "max_depth": "Profundidade máxima de cada árvore. Valores altos capturam padrões complexos, mas podem decorar os dados (overfitting).",
        "learning_rate": "Taxa de aprendizado. Valores menores (ex: 0.01) exigem mais árvores, mas geram modelos mais precisos.",
        "subsample": "Fração de dados usada para treinar cada árvore. Valores menores (ex: 0.8) previnem overfitting.",
        "colsample_bytree": "Fração de features considerada por cada árvore. Valores menores trazem mais aleatoriedade.",
        "reg_alpha": "Regularização L1 (Lasso). Penaliza a complexidade do modelo.",
        "reg_lambda": "Regularização L2 (Ridge). Penaliza a complexidade do modelo.",
        "min_child_weight": "Peso mínimo em uma folha (XGBoost). Aumentar previne overfitting.",
        "gamma": "Redução mínima de perda para criar uma nova divisão. Aumentar torna o modelo conservador.",
        "min_child_samples": "Número mínimo de amostras em uma folha (LightGBM). Aumentar suaviza o modelo.",
        "min_samples_split": "Número mínimo de amostras para dividir um nó. Aumentar previne overfitting.",
        "min_samples_leaf": "Número mínimo de amostras em uma folha. Aumentar suaviza as previsões extremas.",
        "alpha": "Parâmetro de regularização. Quanto maior, mais simples o modelo fica, evitando overfitting.",
        "l1_ratio": "Usado no ElasticNet. Mistura entre Lasso (1.0) e Ridge (0.0).",
        "seasonality_mode": "Multiplicativo é ideal para vendas que crescem proporcionalmente. Aditivo mantém a amplitude dos picos constante.",
        "changepoint_prior_scale": "Aumente para permitir que o modelo mude de tendência com mais frequência. Útil para linhas achatadas.",
        "seasonality_prior_scale": "Força da sazonalidade semanal. Aumentar dá mais peso aos padrões semanais.",
        "subsample_freq": "Frequência de bagging do LightGBM. Zero desativa o uso de subsample.",
        "random_state": "Semente para tornar resultados aleatórios reprodutíveis."
    }

    for nome_modelo, info in MODELOS_DISPONIVEIS.items():
        with colunas[col_idx % 3]:
            with st.container(border=True):
                incluir = st.checkbox(
                    f"Incluir {nome_modelo}",
                    value=True,
                )
                
                if incluir:
                    params = info["default_params"].copy()
                    for param_name, param_range in info['param_ranges'].items():
                        help_msg = help_texts.get(param_name, "Ajuste este hiperparâmetro.")
                        default_val = params.get(param_name, param_range['min'])
                        if param_name == "random_state":
                            params[param_name] = st.number_input(
                                f"{param_name} ({nome_modelo})",
                                min_value=int(param_range["min"]),
                                max_value=int(param_range["max"]),
                                value=int(default_val),
                                step=int(param_range["step"]),
                                help=help_msg,
                            )
                        else:
                            params[param_name] = st.slider(
                                f"{param_name} ({nome_modelo})",
                                min_value=param_range['min'],
                                max_value=param_range['max'],
                                value=default_val,
                                step=param_range['step'],
                                help=help_msg,
                            )

                    for param_name, options in info.get("param_options", {}).items():
                        default_val = params.get(param_name, options[0])
                        default_index = options.index(default_val) if default_val in options else 0
                        params[param_name] = st.selectbox(
                            f"{param_name} ({nome_modelo})",
                            options=options,
                            index=default_index,
                            format_func=lambda value: str(value),
                            help=help_texts.get(param_name, "Selecione o valor do hiperparâmetro."),
                        )
                    
                    configs_finais[nome_modelo] = params
        col_idx += 1

    st.markdown("---")
    
    if st.button(
        "🚀 Treinar e Comparar Modelos",
        type="primary",
        width='stretch',
        disabled=(valid_days < 150),
    ):
        if not configs_finais:
            st.warning("Selecione pelo menos um modelo para treinar.")
        else:
            with st.spinner(f"Treinando modelos diários em {source}.csv..."):
                try:
                    results, trained_models, dados_grafico = train_and_compare_models_daily(df, target_col='money', models_config=configs_finais)
                except (ValueError, RuntimeError) as exc:
                    st.error(f"Treinamento não concluído: {exc}")
                else:
                    st.session_state['results_comparacao'] = results
                    st.session_state['trained_models'] = trained_models
                    st.session_state['dados_grafico_teste'] = dados_grafico
                    st.session_state['ultima_configuracao'] = configs_finais
                    st.session_state['source_file'] = source
                    st.success("Treinamento concluído com sucesso!")

    st.divider()

    # --- RESULTADOS DA COMPARAÇÃO ---
    if 'results_comparacao' in st.session_state:
        st.subheader("🏆 Ranking de Modelos")
        results = st.session_state['results_comparacao']
        
        df_results = pd.DataFrame(results).T
        df_results = df_results.reset_index().rename(columns={'index': 'Modelo'})
        
        if 'Erro' in df_results.columns:
            df_erros = df_results[df_results['Erro'].notna()]
            if not df_erros.empty:
                st.error("Alguns modelos falharam no treinamento:")
                for _, row in df_erros.iterrows():
                    st.write(f"- **{row['Modelo']}**: {row['Erro']}")
                df_results = df_results[df_results['Erro'].isna()].drop(columns=['Erro'])
        
        if not df_results.empty:
            ranking_metric = st.selectbox(
                "Métrica principal do ranking",
                options=["WAPE (%)", "MAE", "RMSE", "R²"],
                index=0,
            )
            if ranking_metric in df_results.columns:
                df_results = df_results.sort_values(
                    ranking_metric,
                    ascending=(ranking_metric != "R²"),
                    na_position="last",
                )
            
            with st.container(border=True):
                colunas_metricas = ['Modelo', 'MAE', 'RMSE', 'R²', 'Desvio R²', 'MAPE (%)', 'WAPE (%)', 'Desvio WAPE (%)', 'F1-Score (Dir.)', 'Tempo (s)']
                colunas_existentes = [c for c in colunas_metricas if c in df_results.columns]
                
                st.dataframe(
                    df_results[colunas_existentes].style.highlight_max(subset=['R²', 'F1-Score (Dir.)'], color='lightgreen')
                                   .highlight_min(subset=['MAE', 'RMSE', 'MAPE (%)', 'WAPE (%)', 'Desvio R²', 'Desvio WAPE (%)', 'Tempo (s)'], color='lightgreen'),
                    width='stretch',
                    hide_index=True
                )
                
            # --- DIAGNÓSTICO DO CAMPEÃO ---
            st.markdown("#### 🩺 Diagnóstico de Saúde do Modelo Campeão")
            melhor_modelo = df_results.iloc[0]['Modelo']
            r2_teste = df_results.iloc[0]['R²']
            f1_teste = df_results.iloc[0].get('F1-Score (Dir.)', 'N/A')
            mape_teste = df_results.iloc[0]['MAPE (%)']
            vies_teste = df_results.iloc[0].get('Viés (R$)', 'N/A')
            config_usada = st.session_state.get('ultima_configuracao', {}).get(melhor_modelo, {})
            
            with st.container(border=True):
                st.markdown(f"##### Modelo campeão: **{melhor_modelo}**")
                col_diag1, col_diag2, col_diag3 = st.columns(3)
                col_diag1.metric(
                    "R² (Poder Explicativo)", r2_teste,
                    help="Valores negativos indicam erro quadrático maior que prever a média dos valores reais daquela janela de validação."
                )
                col_diag2.metric(
                    "F1-Score (Direção)", f"{f1_teste}%",
                    help="Mede a capacidade do modelo de acertar a direção do mercado (se o faturamento vai subir ou descer). 100% é perfeito."
                )
                col_diag3.metric(
                    "MAPE (Erro Percentual)", f"{mape_teste}%",
                    help="Erro Percentual Médio. Indica o quanto o modelo erra em relação ao valor real. Quanto menor, melhor."
                )
                
                st.markdown("---")

                with st.expander("Hiperparâmetros configurados no treinamento", expanded=True):
                    if config_usada:
                        st.json(config_usada)
                        st.caption(
                            "Valores selecionados na interface e passados ao modelo. "
                            "Padrões internos da biblioteca podem existir além destes."
                        )
                    elif melhor_modelo in {
                        "Naive (dia anterior)",
                        "Média do treino",
                        "Média por dia da semana",
                        "Naive sazonal (7 dias)",
                    }:
                        st.info(
                            "Este baseline é uma regra de referência e não possui "
                            "hiperparâmetros configuráveis."
                        )
                    else:
                        st.warning(
                            "A configuração desta execução não está disponível na "
                            "sessão. Treine e compare novamente para exibir os "
                            "hiperparâmetros usados."
                        )
                
                if r2_teste < 0:
                    st.error(f"""
                    🚨 **Diagnóstico Crítico:** O R² está negativo. O erro quadrático foi maior que a referência que prevê a média dos valores reais em cada janela avaliada.
                    
                    **O que fazer?** Compare o WAPE com as baselines e verifique as datas com maiores erros antes de promover o modelo.
                    """)
                elif r2_teste < 0.3:
                    st.warning(f"""
                    ⚠️ **Diagnóstico de Alerta:** O modelo tem baixo poder explicativo (R² de **{r2_teste}**). O viés médio foi de **R$ {vies_teste}**.
                    
                    Consulte as recomendações abaixo e compare as métricas com as baselines antes de selecionar um modelo.
                    """)
                else:
                    st.success(f"""
                    ✅ **Resultado promissor na validação temporal:** R² de **{r2_teste}** e F1 de direção de **{f1_teste}%**.

                    Isso não aprova automaticamente o modelo para produção. Confira o holdout final, as métricas de negócio e as premissas do calendário antes da promoção.
                    """)
            
            # --- VISUALIZAÇÃO COMPARATIVA ---
            st.markdown("#### Visualização Comparativa")
            
            col_g1, col_g2 = st.columns(2)
            
            with col_g1:
                fig_r2 = px.bar(df_results, x='Modelo', y='R²', text='R²', title="Poder Explicativo (R²)", template="plotly_white", color_discrete_sequence=['#6F4E37'])
                fig_r2.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                st.plotly_chart(fig_r2, width='stretch')
                
            with col_g2:
                fig_mape = px.bar(df_results, x='Modelo', y='MAPE (%)', text='MAPE (%)', title="Erro Percentual Médio (MAPE)", template="plotly_white", color_discrete_sequence=['#A67B5B'])
                fig_mape.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
                st.plotly_chart(fig_mape, width='stretch')

            # --- GRÁFICO COMPARATIVO: TODOS VS REAL ---
            st.markdown("#### 📈 Backtesting Visual: Todos os Modelos vs Real")
            st.caption("Compare o comportamento das previsões de cada modelo contra a linha real (preta). O ideal é que as linhas coloridas sigam os picos da linha real.")
            
            if 'dados_grafico_teste' in st.session_state:
                df_graf = st.session_state['dados_grafico_teste']
                
                fig_comp = go.Figure()
                
                fig_comp.add_trace(go.Scatter(
                    x=df_graf['Data'], y=df_graf['Real'], 
                    mode='lines', name='Real (Histórico)', 
                    line=dict(color='#333333', width=3)
                ))
                
                paleta = px.colors.qualitative.Plotly
                for i, col in enumerate(df_graf.columns):
                    if col.startswith('Previsto_'):
                        nome_modelo = col.replace('Previsto_', '')
                        fig_comp.add_trace(go.Scatter(
                            x=df_graf['Data'], y=df_graf[col], 
                            mode='lines', name=f'Previsto {nome_modelo}', 
                            line=dict(width=1.5, color=paleta[i % len(paleta)])
                        ))
                
                fig_comp.update_layout(
                    template="plotly_white", 
                    hovermode="x unified", 
                    yaxis_title="Faturamento (R$)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_comp, width='stretch')

                st.markdown("#### 🧠 Leitura do Backtesting Visual")
                st.caption(
                    f"A leitura abaixo corresponde a **{melhor_modelo}**, "
                    "selecionado pela métrica principal escolhida no ranking."
                )
                st.markdown("**O que fazer para melhorar?**")
                recomendacoes = build_improvement_recommendations(
                    melhor_modelo,
                    df_results.iloc[0].to_dict(),
                    config_usada,
                    source_age_days=age_days,
                )
                for recomendacao in recomendacoes:
                    st.markdown(f"- {recomendacao}")