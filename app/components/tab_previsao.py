import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sqlite3
import os
import json
import joblib
from src.data_loader import load_real_data
from src.model_trainer import backtest_model, PRD_DIR
from src.observability_db import init_db, DB_PATH
import warnings
warnings.filterwarnings('ignore')

def render():
    st.header("📈 Previsão de Demanda e Faturamento")
    st.markdown("Projeções baseadas na validação do modelo em produção.")
    
    df = load_real_data()
    if df.empty:
        st.warning("Sem dados.")
        return

    # --- 1. RECUPERANDO A VERSÃO DO MODELO EM PRODUÇÃO ---
    init_db()
    conn = sqlite3.connect(DB_PATH)
    try:
        query_prod = "SELECT * FROM training_runs WHERE status = 'production' ORDER BY timestamp DESC LIMIT 1"
        df_prod = pd.read_sql_query(query_prod, conn)
        
        if not df_prod.empty:
            prod = df_prod.iloc[0]
            data_treino = str(prod['timestamp'])[:10] 
            st.info(f"🤖 **Modelo em Produção (Banco):** {prod['model_name']} | **Data do Treino:** {data_treino} | **R²:** {prod['r2']}")
        else:
            st.warning("⚠️ **Modelo em Produção:** Nenhum modelo promovido no banco.")
    except Exception as e:
        st.warning(f"Erro ao buscar modelo em produção no banco: {e}")
    finally:
        conn.close()

    # --- 2. LENDO OS METADADOS DO DISCO ---
    meta_path = os.path.join(PRD_DIR, "production_metadata.json")
    nome_modelo_prod = "Modelo Padrão (Fallback)"
    data_promocao = "N/A"
    
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
                nome_modelo_prod = meta.get('model_name', 'Desconhecido')
                data_promocao = meta.get('promoted_at', 'N/A')
        except Exception as e:
            st.error(f"Erro ao ler metadados do disco: {e}")

    # --- PARTE 1: BACKTESTING ---
    st.subheader("🎯 Validação do Modelo (Backtesting)")
    st.markdown("O modelo é treinado no passado (80% dos dados) e testado no futuro (20% dos dados).")
    
    with st.container(border=True):
        granularidade_bt = st.radio("Granularidade do Backtesting:", ["Diário", "Horário"], horizontal=True)
        is_hourly_bt = granularidade_bt == "Horário"
        
        df_resultado_bt, metricas_bt = backtest_model(
            df, target_col='money', test_size=0.2, 
            granularity='hourly' if is_hourly_bt else 'daily'
        )
        
        is_prophet = nome_modelo_prod == 'Prophet'
        
        datas_completas = df['date'] if 'date' in df.columns else df['datetime']
        df_geral = pd.DataFrame({'Data': pd.to_datetime(datas_completas), 'Real': df['money']})
        
        df_geral['Data_Ajustada'] = df_geral['Data'] - pd.Timedelta(hours=4)
        df_geral['Data_Dia'] = df_geral['Data_Ajustada'].dt.date
        df_geral_diario = df_geral.groupby('Data_Dia')['Real'].sum().reset_index()
        df_geral_diario['Data_Dia'] = pd.to_datetime(df_geral_diario['Data_Dia'])
        
        index_corte = int(len(df_geral_diario) * 0.8)
        data_corte = df_geral_diario['Data_Dia'].iloc[index_corte]
        
        # --- GRÁFICO DE VISÃO COMPLETA ---
        st.markdown("#### Visão Geral do Treinamento e Teste")
        fig_geral = go.Figure()
        fig_geral.add_trace(go.Scatter(x=df_geral_diario['Data_Dia'], y=df_geral_diario['Real'], mode='lines', name='Faturamento Real', line=dict(color='#D3D3D3', width=2)))
        fig_geral.add_vline(x=data_corte, line_width=2, line_dash="dash", line_color="#6F4E37", annotation_text="Início do Teste (20%)", annotation_position="top right")
        
        df_teste_diario = df_geral_diario[df_geral_diario['Data_Dia'] >= data_corte]
        fig_geral.add_trace(go.Scatter(x=df_teste_diario['Data_Dia'], y=df_teste_diario['Real'], mode='lines', name='Real (Período de Teste)', line=dict(color='#6F4E37', width=2)))
        
        fig_geral.update_layout(template="plotly_white", title="Visão Geral: Divisão de Treino (80%) e Teste (20%)", hovermode="x unified", yaxis_title="Faturamento (R$)", margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_geral, width='stretch')
        st.divider()

        # --- GRÁFICO DE BACKTESTING DETALHADO ---
        st.markdown("#### Detalhamento do Backtesting (Período de Teste)")
        
        if not is_prophet:
            df_resultado_bt['Data_Ajustada'] = pd.to_datetime(df_resultado_bt['Data']) - pd.Timedelta(hours=4)
            df_resultado_bt['Data_Dia'] = df_resultado_bt['Data_Ajustada'].dt.date
            df_bt_plot_agrupado = df_resultado_bt.groupby('Data_Dia')[['Real', 'Previsto']].sum().reset_index()
            df_bt_plot_agrupado['Data_Dia'] = pd.to_datetime(df_bt_plot_agrupado['Data_Dia'])
            x_plot, y_real, y_prev = df_bt_plot_agrupado['Data_Dia'], df_bt_plot_agrupado['Real'], df_bt_plot_agrupado['Previsto']
        else:
            df_resultado_bt['Data'] = pd.to_datetime(df_resultado_bt['Data'])
            x_plot, y_real, y_prev = df_resultado_bt['Data'], df_resultado_bt['Real'], df_resultado_bt['Previsto']
        
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=x_plot, y=y_real, mode='lines', name='Real (Histórico)', line=dict(color='#6F4E37', width=2)))
        fig_bt.add_trace(go.Scatter(x=x_plot, y=y_prev, mode='lines', name='Previsto pelo Modelo', line=dict(color='#D2B48C', width=2, dash='dot')))
        
        fig_bt.update_layout(
            template="plotly_white", 
            title=f"Backtesting: Real vs Previsto ({nome_modelo_prod})", 
            hovermode="x unified", 
            yaxis_title="Faturamento (R$)"
        )
        st.plotly_chart(fig_bt, width='stretch')
        
        with st.expander("Ver dados brutos (Backtesting)"):
            st.info("💡 **Insight:** A tabela mostra as transações horárias, mas o gráfico acima foi agrupado por dia para facilitar a comparação.")
            df_bt_display = df_resultado_bt.copy()
            df_bt_display['Data'] = pd.to_datetime(df_bt_display['Data']).dt.strftime('%d/%m/%Y %H:%M')
            df_bt_display = df_bt_display.sort_values('Data')
            df_bt_display = df_bt_display[['Data', 'Real', 'Previsto']].rename(columns={'Real': 'Venda Real (R$)', 'Previsto': 'Venda Prevista (R$)'})
            st.dataframe(df_bt_display.style.format({"Venda Real (R$)": "R$ {:.2f}", "Venda Prevista (R$)": "R$ {:.2f}"}), width='stretch', hide_index=True)
        
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Erro Médio (MAE)", f"R$ {metricas_bt['mae']}")
        col_m2.metric("Erro Quadrático (RMSE)", f"R$ {metricas_bt['rmse']}")
        col_m3.metric("Poder Explicativo (R²)", f"{metricas_bt['r2']}")

    st.divider()

    # --- PARTE 2: PROJEÇÕES FUTURAS ---
    st.subheader("🔮 Projeções Futuras")
    
    prod_model_path = os.path.join(PRD_DIR, "production_model.pkl")
    model_prod = None
    is_prophet_prod = False
    
    if os.path.exists(prod_model_path):
        try:
            model_prod = joblib.load(prod_model_path)
            if model_prod.__class__.__name__ == 'Prophet':
                is_prophet_prod = True
        except Exception as e:
            st.error(f"Erro ao carregar o modelo em produção: {e}")

    if model_prod is None:
        st.error("🚫 **Projeção indisponível.** Nenhum modelo em produção foi encontrado.")
    else:
        # Seletor de Granularidade da Previsão
        granularidade_prev = st.radio("Granularidade da Previsão:", ["Diário", "Horário"], horizontal=True)
        is_hourly_prev = granularidade_prev == "Horário"
        
        df_diario = df.groupby('date')['money'].sum().reset_index().sort_values('date')
        ultima_data = df_diario['date'].max()
        
        def gerar_grafico_projecao(dias, titulo, is_hourly=False):
            if is_hourly:
                # Lógica Horária
                ultima_data_hora = df['datetime'].max()
                datas_futuras = pd.date_range(start=ultima_data_hora + pd.Timedelta(hours=1), periods=dias*24, freq='h')
                historico_recente = df.groupby(df['datetime'].dt.floor('h'))['money'].sum().tail(24).tolist()
                
                features_modelo = ['hour', 'day_of_week', 'month', 'day', 'is_weekend', 'is_payday', 'is_chuva', 'temperature_2m', 'lag_1h', 'lag_24h', 'rolling_mean_3h']
                previsao = []
                
                for i, data_futura in enumerate(datas_futuras):
                    df_futuro = pd.DataFrame({'datetime': [data_futura]})
                    df_futuro['hour'] = df_futuro['datetime'].dt.hour
                    df_futuro['day_of_week'] = df_futuro['datetime'].dt.dayofweek
                    df_futuro['month'] = df_futuro['datetime'].dt.month
                    df_futuro['day'] = df_futuro['datetime'].dt.day
                    df_futuro['is_weekend'] = df_futuro['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
                    df_futuro['is_payday'] = df_futuro['day'].apply(lambda x: 1 if x in [5, 20] else 0)
                    df_futuro['is_chuva'] = 0 
                    df_futuro['temperature_2m'] = 20.0
                    df_futuro['lag_1h'] = historico_recente[-1] if len(historico_recente) >= 1 else 0
                    df_futuro['lag_24h'] = historico_recente[-24] if len(historico_recente) >= 24 else historico_recente[0]
                    df_futuro['rolling_mean_3h'] = np.mean(historico_recente[-3:]) if len(historico_recente) >= 3 else np.mean(historico_recente)
                    
                    pred_valor = model_prod.predict(df_futuro[features_modelo])[0]
                    historico_recente.append(pred_valor)
                    previsao.append(pred_valor)
                
                df_previsao_raw = pd.DataFrame({'Data': datas_futuras, 'Faturamento_Previsto': previsao})
                df_prev_diario = df_previsao_raw.groupby(df_previsao_raw['Data'].dt.date)['Faturamento_Previsto'].sum().reset_index()
                x_prev = df_prev_diario['Data']
                y_prev = df_prev_diario['Faturamento_Previsto']
            
            else:
                # Lógica Diária (CORRIGIDA)
                ultima_data = df['date'].max()
                datas_futuras = pd.date_range(start=ultima_data + pd.Timedelta(days=1), periods=dias)
                historico_recente = df.groupby('date')['money'].sum().tail(30).tolist()
                
                # Pega as features que o modelo espera
                if hasattr(model_prod, 'feature_names_in_'):
                    features_modelo = list(model_prod.feature_names_in_)
                else:
                    features_modelo = ['day_of_week', 'month', 'day', 'is_weekend', 'lag_1', 'lag_7', 'rolling_mean_7', 'is_payday', 'is_holiday']
                
                previsao = []
                
                for i, data_futura in enumerate(datas_futuras):
                    df_futuro = pd.DataFrame({'date': [data_futura]})
                    df_futuro['day_of_week'] = df_futuro['date'].dt.dayofweek
                    df_futuro['month'] = df_futuro['date'].dt.month
                    df_futuro['day'] = df_futuro['date'].dt.day
                    df_futuro['is_weekend'] = df_futuro['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
                    df_futuro['is_payday'] = df_futuro['day'].apply(lambda x: 1 if x in [5, 20] else 0)
                    df_futuro['is_holiday'] = 0 # Simulando sem feriados
                    
                    # Lags Diários (protegidos contra índice fora do range)
                    df_futuro['lag_1'] = historico_recente[-1] if len(historico_recente) >= 1 else 0
                    df_futuro['lag_7'] = historico_recente[-7] if len(historico_recente) >= 7 else historico_recente[0]
                    df_futuro['rolling_mean_7'] = np.mean(historico_recente[-7:]) if len(historico_recente) >= 7 else np.mean(historico_recente)
                    
                    pred_valor = model_prod.predict(df_futuro[features_modelo])[0]
                    historico_recente.append(pred_valor)
                    previsao.append(pred_valor)
                
                df_previsao_raw = pd.DataFrame({'Data': datas_futuras, 'Faturamento_Previsto': previsao})
                x_prev = df_previsao_raw['Data']
                y_prev = df_previsao_raw['Faturamento_Previsto']
            
            fig = go.Figure()
            df_recente = df.groupby('date')['money'].sum().reset_index().tail(30)
            fig.add_trace(go.Scatter(x=df_recente['date'], y=df_recente['money'], name="Histórico Recente", line=dict(color='#6F4E37')))
            fig.add_trace(go.Scatter(x=x_prev, y=y_prev, name="Previsão", line=dict(color='#A67B5B', dash='dash')))
            fig.update_layout(template="plotly_white", title=titulo, yaxis_title="Faturamento (R$)", hovermode="x unified")
            
            return fig, sum(previsao), df_previsao_raw

        # Gráficos de Contexto
        st.markdown("#### Entendendo o Modelo")
        col_ctx1, col_ctx2 = st.columns(2)
        
        with col_ctx1:
            with st.container(border=True):
                st.markdown("**📈 Tendência de Faturamento (Média Móvel 7 dias)**")
                df_diario['media_movel'] = df_diario['money'].rolling(window=7).mean()
                fig_tend = go.Figure()
                fig_tend.add_trace(go.Scatter(x=df_diario['date'], y=df_diario['media_movel'], name="Tendência", line=dict(color='#5C4033', width=3)))
                fig_tend.update_layout(template="plotly_white", margin=dict(l=0, r=0, t=10, b=0), height=250)
                st.plotly_chart(fig_tend, width='stretch')
                if len(df_diario) >= 60:
                    ultimos_30 = df_diario['money'].tail(30).mean()
                    anteriores_30 = df_diario['money'].tail(60).head(30).mean()
                    variacao = ((ultimos_30 - anteriores_30) / anteriores_30) * 100
                    if variacao > 0: st.success(f"💡 **Insight:** A tendência é de **crescimento**. O faturamento médio diário dos últimos 30 dias é {variacao:.1f}% maior que no mês anterior.")
                    else: st.warning(f"💡 **Insight:** A tendência é de **queda**. O faturamento médio diário dos últimos 30 dias caiu {abs(variacao):.1f}% em relação ao mês anterior.")

        with col_ctx2:
            with st.container(border=True):
                st.markdown("**📊 Sazonalidade Semanal (Dias da Semana)**")
                dias_nomes = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom']
                df_diario['dia_semana'] = df_diario['date'].dt.dayofweek
                media_por_dia = df_diario.groupby('dia_semana')['money'].mean().reset_index()
                media_por_dia['Dia'] = media_por_dia['dia_semana'].map(lambda x: dias_nomes[x])
                fig_saz = px.bar(media_por_dia, x='Dia', y='money', color='money', color_continuous_scale=['#D2B48C', '#5C4033'], labels={'money': 'Média (R$)'})
                fig_saz.update_layout(template="plotly_white", coloraxis_showscale=False, margin=dict(l=0, r=0, t=10, b=0), height=250)
                st.plotly_chart(fig_saz, width='stretch')
                idx_max = media_por_dia['money'].idxmax()
                idx_min = media_por_dia['money'].idxmin()
                dia_forte = media_por_dia.loc[idx_max, 'Dia']
                dia_fraco = media_por_dia.loc[idx_min, 'Dia']
                st.success(f"💡 **Insight:** O dia mais forte é **{dia_forte}** e o mais fraco é **{dia_fraco}**.")

        # Detalhamento das Previsões
        st.markdown("#### Detalhamento das Previsões")
        col_prev1, col_prev2 = st.columns(2)
        
        with col_prev1:
            with st.container(border=True):
                fig_7, total_7, df_raw_7 = gerar_grafico_projecao(7, "Curto Prazo (7 dias)", is_hourly=is_hourly_prev)
                st.plotly_chart(fig_7, width='stretch')
                with st.expander("Ver dados brutos (7d)"):
                    df_display_7d = df_raw_7.copy()
                    df_display_7d['Data'] = pd.to_datetime(df_display_7d['Data']).dt.strftime('%d/%m/%Y %H:%M')
                    st.dataframe(df_display_7d.style.format({"Faturamento_Previsto": "R$ {:.2f}"}), width='stretch')
                st.metric("Faturamento Previsto (7d)", f"R$ {total_7:,.2f}")
                media_7d_historica = df_diario['money'].tail(7).sum()
                variacao_7d = ((total_7 - media_7d_historica) / media_7d_historica) * 100 if media_7d_historica > 0 else 0
                if variacao_7d > 0: st.success(f"💡 **Insight:** A previsão para os próximos 7 dias é **{variacao_7d:.1f}% maior** que o faturamento da última semana.")
                else: st.info(f"💡 **Insight:** A previsão para os próximos 7 dias é **{abs(variacao_7d):.1f}% menor** que o faturamento da última semana.")

        with col_prev2:
            with st.container(border=True):
                fig_30, total_30, df_raw_30 = gerar_grafico_projecao(30, "Médio Prazo (30 dias)", is_hourly=is_hourly_prev)
                st.plotly_chart(fig_30, width='stretch')
                with st.expander("Ver dados brutos (30d)"):
                    df_display_30d = df_raw_30.copy()
                    df_display_30d['Data'] = pd.to_datetime(df_display_30d['Data']).dt.strftime('%d/%m/%Y %H:%M')
                    st.dataframe(df_raw_30.style.format({"Faturamento_Previsto": "R$ {:.2f}"}), width='stretch')
                st.metric("Faturamento Previsto (30d)", f"R$ {total_30:,.2f}")
                st.session_state['faturamento_previsto_30d'] = total_30
                media_30d_historica = df_diario['money'].tail(30).sum()
                variacao_30d = ((total_30 - media_30d_historica) / media_30d_historica) * 100 if media_30d_historica > 0 else 0
                if variacao_30d > 0: st.success(f"💡 **Insight:** Projeção otimista! O próximo mês deve faturar **{variacao_30d:.1f}% a mais** que o mês atual.")
                else: st.warning(f"💡 **Insight:** Projeção de cautela. O próximo mês deve faturar **{abs(variacao_30d):.1f}% a menos** que o mês atual.")

    # --- PARTE 3: IMPACTO TRIBUTÁRIO ---
    st.divider()
    st.subheader("💰 Estimativa de Impacto Tributário")
    st.info("💡 Para uma simulação mais completa, acesse a aba **💰 Tributário** no menu lateral.")
    
    if 'total_30' in locals():
        with st.container(border=True):
            aliquota = st.slider("Ajuste a Alíquota Média de Imposto (%)", min_value=1.0, max_value=30.0, value=12.0, step=0.5) / 100
            imposto_30 = total_30 * aliquota
            faturamento_liquido = total_30 - imposto_30
            col_t1, col_t2, col_t3 = st.columns(3)
            col_t1.metric("Faturamento Bruto (30d)", f"R$ {total_30:,.2f}")
            col_t2.metric(f"Imposto Estimado ({aliquota*100}%)", f"- R$ {imposto_30:,.2f}", delta_color="inverse")
            col_t3.metric("Faturamento Líquido", f"R$ {faturamento_liquido:,.2f}")
            st.success(f"💡 **Insight:** Com a alíquota de {aliquota*100}%, você precisará reservar **R$ {imposto_30:,.2f}** do faturamento bruto previsto apenas para impostos.")