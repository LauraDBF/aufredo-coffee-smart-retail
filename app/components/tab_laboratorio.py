import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.data_loader import load_real_data
from src.model_trainer import train_and_compare_models_daily, train_and_compare_models_hourly
from src.model_registry import MODELOS_DISPONIVEIS

def render():
    st.header("🧪 Laboratório e Validação de Modelos")
    st.markdown("Treine, compare e selecione o melhor modelo para a cafeteria diretamente pela interface.")
    
    df = load_real_data()
    if df.empty:
        st.warning("Sem dados.")
        return

    st.divider()

    # --- CONFIGURAÇÃO DOS MODELOS ---
    st.subheader("⚙️ Configuração dos Modelos")
    
    granularidade = st.radio(
        "Escolha a granularidade do treinamento:", 
        ["Diário (Estratégico)", "Horário (Operacional)"], 
        horizontal=True
    )
    is_hourly = granularidade == "Horário (Operacional)"
    
    st.markdown("Selecione os modelos e ajuste seus hiperparâmetros:")
    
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
        "holidays_prior_scale": "Força dos feriados (se houver). Aumentar faz o modelo reagir mais aos feriados."
    }

    for nome_modelo, info in MODELOS_DISPONIVEIS.items():
        with colunas[col_idx % 3]:
            with st.container(border=True):
                incluir = st.checkbox(f"Incluir {nome_modelo}", value=(nome_modelo in ["Random Forest", "XGBoost"]))
                
                if incluir:
                    params = {}
                    for param_name, param_range in info['param_ranges'].items():
                        help_msg = help_texts.get(param_name, "Ajuste este hiperparâmetro.")
                        default_val = info['default_params'].get(param_name, param_range['min'])
                        
                        params[param_name] = st.slider(
                            f"{param_name} ({nome_modelo})", 
                            min_value=param_range['min'], 
                            max_value=param_range['max'], 
                            value=default_val, 
                            step=param_range['step'],
                            help=help_msg
                        )
                    
                    if nome_modelo == "Prophet":
                        params['seasonality_mode'] = st.selectbox(
                            "Modo de Sazonalidade", 
                            ["multiplicative", "additive"], 
                            index=0,
                            help=help_texts["seasonality_mode"]
                        )
                        params['weekly_seasonality'] = True
                        params['yearly_seasonality'] = False
                    
                    configs_finais[nome_modelo] = params
        col_idx += 1

    st.markdown("---")
    
    if st.button("🚀 Treinar e Comparar Modelos", type="primary", width='stretch'):
        if not configs_finais:
            st.warning("Selecione pelo menos um modelo para treinar.")
        else:
            with st.spinner(f"Treinando modelos ({granularidade})... Isso pode levar alguns segundos."):
                if is_hourly:
                    results, trained_models, dados_grafico = train_and_compare_models_hourly(df, target_col='money', models_config=configs_finais)
                else:
                    results, trained_models, dados_grafico = train_and_compare_models_daily(df, target_col='money', models_config=configs_finais)
                
                st.session_state['results_comparacao'] = results
                st.session_state['trained_models'] = trained_models
                st.session_state['dados_grafico_teste'] = dados_grafico
                st.session_state['ultima_configuracao'] = configs_finais
                st.session_state['is_hourly'] = is_hourly
                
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
            if 'R²' in df_results.columns:
                df_results = df_results.sort_values('R²', ascending=False)
            
            with st.container(border=True):
                colunas_metricas = ['Modelo', 'MAE', 'RMSE', 'R²', 'Desvio R²', 'MAPE (%)', 'F1-Score (Dir.)', 'Tempo (s)']
                colunas_existentes = [c for c in colunas_metricas if c in df_results.columns]
                
                st.dataframe(
                    df_results[colunas_existentes].style.highlight_max(subset=['R²', 'F1-Score (Dir.)'], color='lightgreen')
                                   .highlight_min(subset=['MAE', 'RMSE', 'MAPE (%)', 'Desvio R²', 'Tempo (s)'], color='lightgreen'),
                    width='stretch',
                    hide_index=True
                )
                
            # --- DIAGNÓSTICO DO CAMPEÃO (COM HELP) ---
            st.markdown("#### 🩺 Diagnóstico de Saúde do Modelo Campeão")
            melhor_modelo = df_results.iloc[0]['Modelo']
            r2_teste = df_results.iloc[0]['R²']
            f1_teste = df_results.iloc[0].get('F1-Score (Dir.)', 'N/A')
            mape_teste = df_results.iloc[0]['MAPE (%)']
            vies_teste = df_results.iloc[0]['Viés (R$)']
            
            with st.container(border=True):
                col_diag1, col_diag2, col_diag3, col_diag4 = st.columns(4)
                col_diag1.metric("Modelo Campeão", melhor_modelo)
                col_diag2.metric(
                    "R² (Poder Explicativo)", r2_teste,
                    help="Indica o quão bem o modelo explica os dados. Varia de 0 a 1. Quanto mais perto de 1, melhor. Valores negativos indicam que o modelo é pior que a média."
                )
                col_diag3.metric(
                    "F1-Score (Direção)", f"{f1_teste}%",
                    help="Mede a capacidade do modelo de acertar a direção do mercado (se o faturamento vai subir ou descer). 100% é perfeito."
                )
                col_diag4.metric(
                    "MAPE (Erro Percentual)", f"{mape_teste}%",
                    help="Erro Percentual Médio. Indica o quanto o modelo erra em relação ao valor real. Quanto menor, melhor."
                )
                
                st.markdown("---")
                
                if r2_teste < 0:
                    st.error(f"""
                    🚨 **Diagnóstico Crítico:** O modelo está com R² negativo. Isso significa que ele está errando mais do que se simplesmente chutássemos a média histórica.
                    
                    **O que isso indica?** Pode haver muitos outliers nos dados ou o modelo escolhido não é adequado para este tipo de série temporal.
                    """)
                elif r2_teste < 0.3:
                    st.warning(f"""
                    ⚠️ **Diagnóstico de Alerta:** O modelo tem um baixo poder explicativo (R² de **{r2_teste}**), mas está conseguindo capturar a direção do mercado (F1-Score de **{f1_teste}%**).
                    
                    **O que isso indica?** O modelo acerta se vai subir ou descer, mas erra a magnitude (o valor em Reais). Note que o viés atual é de **R$ {vies_teste}**.
                    
                    **Próximo passo:** Tente ajustar os hiperparâmetros abaixo ou trocar o algoritmo.
                    """)
                else:
                    st.success(f"""
                    ✅ **Diagnóstico Saudável:** O modelo demonstra um bom poder explicativo (R² de **{r2_teste}**) e uma direção assertiva (F1-Score de **{f1_teste}%**).
                    
                    **O que isso indica?** O modelo está pronto para ser promovido para produção e começar a guiar as decisões da cafeteria!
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

                # --- LEITURA INTELIGENTE DO GRÁFICO ---
                st.markdown("#### 🧠 Leitura do Backtesting Visual")
                
                melhor_modelo_nome = df_results.iloc[0]['Modelo']
                melhor_r2 = df_results.iloc[0]['R²']
                config_usada = st.session_state.get('ultima_configuracao', {}).get(melhor_modelo_nome, {})
                
                desvio_r2 = df_results.iloc[0].get('Desvio R²', 'N/A')
                tempo_treino = df_results.iloc[0].get('Tempo (s)', 'N/A')

                texto_analise = f"""
                Ao analisar o gráfico comparativo, fica evidente que o **{melhor_modelo_nome}** foi o que melhor conseguiu capturar as oscilações da linha preta (Real), com um R² médio de **{melhor_r2}** e um tempo de treino de **{tempo_treino}s**.
                
                **Análise de Estabilidade (Múltiplos Splits):**
                O modelo foi testado em 3 janelas de tempo diferentes. O Desvio Padrão do R² foi de **{desvio_r2}**. 
                *   Se o desvio for baixo (ex: < 0.05), o modelo é **confiável** e mantém a performance no tempo.
                *   Se o desvio for alto (ex: > 0.10), o modelo é **instável** (foi bem em um período e mal em outro).
                
                **O que fazer para melhorar?**
                """
                st.info(texto_analise)

                # --- SUGESTÕES DE AJUSTE DE PARÂMETROS (TEXTOS MELHORADOS) ---
                if melhor_modelo_nome in ["Random Forest", "XGBoost", "Gradient Boosting", "LightGBM"]:
                    st.markdown("**Ajuste Fino Sugerido (válido para modelos baseados em árvore):**")
                    
                    max_depth_atual = config_usada.get('max_depth', 'N/A')
                    n_estimators_atual = config_usada.get('n_estimators', 'N/A')
                    lr_atual = config_usada.get('learning_rate', 'N/A')
                    
                    col_sug1, col_sug2 = st.columns(2)
                    
                    with col_sug1:
                        st.warning(f"""
                        **⚠️ Overfitting (Modelo "Decorou" os dados):**
                        *   **O que significa:** O modelo aprendeu tão bem os dados históricos (incluindo ruídos) que, ao prever o futuro, ele se perde e erra feio.
                        *   **Como identificar:** A linha de previsão fica muito "colada" na linha real no passado, mas no futuro oscila de forma exagerada.
                        *   **Ação no `max_depth`:** Você usou **`{max_depth_atual}`**. Tente reduzir para **`{max(3, int(max_depth_atual) - 2) if isinstance(max_depth_atual, (int, float)) else 5}`**.
                        *   **Ação no `n_estimators`:** Você usou **`{n_estimators_atual}`**. Tente aumentar para **`{int(n_estimators_atual) + 100 if isinstance(n_estimators_atual, (int, float)) else 300}`**.
                        """)
                    with col_sug2:
                        sugestao_lr = ""
                        if 'learning_rate' in config_usada:
                            sugestao_lr = f"*   **Ação no `learning_rate`:** Você usou **`{lr_atual}`**. Tente diminuir para **`{round(float(lr_atual) / 2, 2) if isinstance(lr_atual, (int, float)) else 0.05}`**."
                        else:
                            sugestao_lr = "*   **`learning_rate`:** Não se aplica a este modelo (Random Forest não usa taxa de aprendizado)."

                        st.warning(f"""
                        **⚠️ Underfitting (Modelo "Simplista"):**
                        *   **O que significa:** O modelo é muito simples para capturar a complexidade dos dados. Ele não consegue aprender nem a tendência básica.
                        *   **Como identificar:** A linha de previsão fica muito "reta" ou "achatada", ignorando os picos e vales da linha real.
                        *   **Ação no `max_depth`:** Você usou **`{max_depth_atual}`**. Tente aumentar para **`{min(20, int(max_depth_atual) + 3) if isinstance(max_depth_atual, (int, float)) else 8}`**.
                        {sugestao_lr}
                        """)
                
                elif melhor_modelo_nome == "Prophet":
                    st.markdown("**Ajuste Fino Sugerido (Prophet):**")
                    st.warning("""
                    **⚠️ O modelo previu uma linha reta/achatada:**
                    *   **Ação:** Aumente o **`changepoint_prior_scale`**. Isso permite que o modelo mude de direção com mais frequência.
                    *   **Ação:** Verifique se o modo de sazonalidade está como **`multiplicative`** (ele lida melhor com picos que crescem).
                    *   **Nota:** O Prophet não usa as features de lags, por isso pode ter mais dificuldade neste dataset específico.
                    """)
                
                elif melhor_modelo_nome in ["Regressão Linear", "Ridge (L2)", "ElasticNet (Linear)"]:
                    st.markdown("**Ajuste Fino Sugerido (Modelos Lineares):**")
                    st.warning("""
                    **⚠️ O modelo previu uma linha reta:**
                    *   A linha reta indica que ele não está capturando a sazonalidade (fins de semana). 
                    *   **Ação:** Ajuste o **`alpha`** ou o **`l1_ratio`**. Se quiser capturar os picos, troque para **`XGBoost`** ou **`Random Forest`**.
                    """)