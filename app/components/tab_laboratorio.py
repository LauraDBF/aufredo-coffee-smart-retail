import streamlit as st
import pandas as pd
import plotly.express as px
import sqlite3
import json
from src.data_loader import load_real_data, prepare_features_for_model
from src.model_trainer import train_and_compare_models
from src.observability_db import init_db, DB_PATH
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
    st.markdown("Selecione os modelos e ajuste seus hiperparâmetros:")
    
    colunas = st.columns(3)
    col_idx = 0
    configs_finais = {}

    # Dicionário para armazenar as explicações dos parâmetros
    help_texts = {
        "n_estimators": "Número de árvores de decisão. Valores maiores previnem overfitting, mas deixam o treino mais lento.",
        "max_depth": "Profundidade máxima de cada árvore. Valores altos capturam padrões complexos, mas podem decorar os dados (overfitting).",
        "learning_rate": "Taxa de aprendizado. Valores menores exigem mais árvores, mas geralmente geram modelos mais precisos.",
        "alpha": "Parâmetro de regularização L2. Quanto maior, mais simples o modelo fica, evitando overfitting.",
        "seasonality_mode": "Multiplicativo é ideal para vendas que crescem proporcionalmente (ex: picos maiores com o tempo). Aditivo mantém a amplitude dos picos constante."
    }

    for nome_modelo, info in MODELOS_DISPONIVEIS.items():
        with colunas[col_idx % 3]:
            with st.container(border=True):
                incluir = st.checkbox(f"Incluir {nome_modelo}", value=(nome_modelo in ["Prophet", "XGBoost"]))
                
                if incluir:
                    params = {}
                    for param_name, param_range in info['param_ranges'].items():
                        # Puxa a explicação do dicionário (ou usa uma padrão se não existir)
                        help_msg = help_texts.get(param_name, "Ajuste este hiperparâmetro.")
                        
                        # Cria o slider com a tooltip "?"
                        params[param_name] = st.slider(
                            f"{param_name} ({nome_modelo})", 
                            min_value=param_range['min'], 
                            max_value=param_range['max'], 
                            value=info['default_params'].get(param_name, param_range['min']), 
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
    
    # Botão para rodar
    if st.button("🚀 Treinar e Comparar Modelos", type="primary", width='stretch'):
        if not configs_finais:
            st.warning("Selecione pelo menos um modelo para treinar.")
        else:
            with st.spinner("Treinando modelos... Isso pode levar alguns segundos."):
                results, trained_models = train_and_compare_models(df, target_col='money', models_config=configs_finais)
                
                st.session_state['results_comparacao'] = results
                st.session_state['trained_models'] = trained_models
                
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
                st.dataframe(
                    df_results.style.highlight_max(subset=['R²'], color='lightgreen')
                                   .highlight_min(subset=['MAE', 'RMSE', 'MAPE (%)'], color='lightgreen'),
                    width='stretch',
                    hide_index=True
                )
                
            st.markdown("#### 🩺 Diagnóstico de Saúde do Modelo Campeão")
            melhor_modelo = df_results.iloc[0]['Modelo']
            r2_teste = df_results.iloc[0]['R²']
            
            with st.container(border=True):
                col_diag1, col_diag2, col_diag3 = st.columns(3)
                col_diag1.metric("Modelo Campeão", melhor_modelo)
                col_diag2.metric("R² (Teste)", r2_teste)
                col_diag3.metric("MAPE (Erro %)", f"{df_results.iloc[0]['MAPE (%)']}%")
                
                if r2_teste < 0:
                    st.error("🚨 **Alerta Crítico:** O modelo está com R² negativo. Ele está prevendo pior que a média histórica. **Sugestão:** Verifique se há outliers nos dados ou tente outro algoritmo (ex: Prophet para séries temporais).")
                elif r2_teste < 0.3:
                    st.warning("⚠️ **Atenção:** O modelo tem baixo poder explicativo (R² < 0.3). **Sugestão:** Adicione mais features ou colete mais dados históricos.")
                else:
                    st.success("✅ **Modelo Saudável:** O modelo apresenta um bom poder explicativo. Pronto para ir para produção!")
            
            st.markdown("#### Visualização Comparativa")
            
            # Gráfico de R² e MAPE lado a lado
            col_g1, col_g2 = st.columns(2)
            
            with col_g1:
                fig_r2 = px.bar(df_results, x='Modelo', y='R²', text='R²', title="Poder Explicativo (R²)", template="plotly_white", color_discrete_sequence=['#6F4E37'])
                fig_r2.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                st.plotly_chart(fig_r2, width='stretch')
                
            with col_g2:
                fig_mape = px.bar(df_results, x='Modelo', y='MAPE (%)', text='MAPE (%)', title="Erro Percentual Médio (MAPE)", template="plotly_white", color_discrete_sequence=['#A67B5B'])
                fig_mape.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
                st.plotly_chart(fig_mape, width='stretch')