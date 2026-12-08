import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import math

def render():
    st.header("📅 Escala e Turnos")
    st.markdown("Estime o dimensionamento da equipe a partir do faturamento previsto e do ticket médio.")
    
    # --- RECUPERANDO DADOS DA PREVISÃO ---
    df_previsao = st.session_state.get('previsao_30d_df', None)
    
    if df_previsao is None:
        st.warning("Gere uma projeção diária na aba **Previsão** antes de dimensionar a equipe.")
        return
    if not {"Data", "Faturamento_Previsto"}.issubset(df_previsao.columns):
        st.error("A projeção disponível não contém as colunas diárias esperadas.")
        return
    df_previsao = df_previsao.copy()
    
    ticket_medio = st.session_state.get("ticket_medio")
    if ticket_medio is None or ticket_medio <= 0:
        st.error("Ticket médio histórico indisponível ou inválido.")
        return

    st.divider()

    # --- PARÂMETROS OPERACIONAIS ---
    st.subheader("⚙️ Parâmetros da Operação")
    st.caption("Ajuste como sua equipe trabalha no dia a dia para calcularmos a escala.")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        clientes_por_hora = st.slider("Clientes por Funcionário / Hora", 5, 30, 15, 1)
        horas_turno = st.slider("Duração do Turno (Horas)", 4, 8, 6, 1)
        capacidade_diaria = clientes_por_hora * horas_turno
        
    with col_p2:
        ticket_medio = st.number_input("Ticket Médio (R$)", min_value=10.0, value=float(ticket_medio), step=1.0)

    st.caption("Clientes e equipe são estimativas: pressupõem que cada registro seja uma transação e que o ticket médio seja representativo.")
    df_previsao['Clientes_Estimados'] = df_previsao['Faturamento_Previsto'] / ticket_medio
    df_previsao['Funcionarios_Necessarios'] = df_previsao['Clientes_Estimados'].apply(lambda x: math.ceil(x / capacidade_diaria))
    df_previsao['Dia_Semana'] = df_previsao['Data'].dt.day_name().map({
        'Monday': 'Seg', 'Tuesday': 'Ter', 'Wednesday': 'Qua', 
        'Thursday': 'Qui', 'Friday': 'Sex', 'Saturday': 'Sáb', 'Sunday': 'Dom'
    })

    st.divider()

    # ==========================================
    # VISÃO 1: PRÓXIMOS 7 DIAS (OPERACIONAL)
    # ==========================================
    st.subheader("📊 Necessidade de Equipe: Próximos 7 dias")
    
    df_7d = df_previsao.head(7).copy()
    
    with st.container(border=True):
        # Gráfico para os 7 dias
        fig_7d = go.Figure()
        fig_7d.add_trace(go.Bar(
            x=df_7d['Data'].dt.strftime('%d/%m (%a)'), y=df_7d['Clientes_Estimados'],
            name='Clientes Estimados', marker_color='#D2B48C', yaxis='y1'
        ))
        fig_7d.add_trace(go.Scatter(
            x=df_7d['Data'].dt.strftime('%d/%m (%a)'), y=df_7d['Funcionarios_Necessarios'],
            name='Funcionários Necessários', mode='lines+markers',
            line=dict(color='#6F4E37', width=4), marker=dict(size=10), yaxis='y2'
        ))
        
        fig_7d.update_layout(
            template="plotly_white", 
            yaxis=dict(title="Clientes", side='left'),
            yaxis2=dict(title="Funcionários", overlaying='y', side='right'),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_7d, width='stretch')
        
        st.dataframe(
            df_7d[['Data', 'Faturamento_Previsto', 'Clientes_Estimados', 'Funcionarios_Necessarios']].style.format({
                'Data': lambda x: x.strftime('%d/%m/%Y'),
                'Faturamento_Previsto': 'R$ {:.2f}',
                'Clientes_Estimados': '{:.0f}',
            }),
            hide_index=True, width='stretch'
        )

    st.divider()

    # ==========================================
    # VISÃO 2: PRÓXIMOS 30 DIAS (ESTRATÉGICO)
    # ==========================================
    st.subheader("📅 Planejamento de Longo Prazo: Próximos 30 dias")
    st.caption("Use esta visão para identificar os picos de demanda do mês e planejar as folgas da equipe.")
    
    with st.container(border=True):
        # Gráfico para os 30 dias
        fig_30d = go.Figure()
        
        # Linha de faturamento
        fig_30d.add_trace(go.Scatter(
            x=df_previsao['Data'], y=df_previsao['Faturamento_Previsto'],
            name='Faturamento Previsto (R$)', mode='lines', line=dict(color='#D3D3D3', width=2), yaxis='y1'
        ))
        
        # Barras de funcionários
        fig_30d.add_trace(go.Bar(
            x=df_previsao['Data'], y=df_previsao['Funcionarios_Necessarios'],
            name='Funcionários Necessários', marker_color='#6F4E37', opacity=0.7, yaxis='y2'
        ))
        
        fig_30d.update_layout(
            template="plotly_white", 
            yaxis=dict(title="Faturamento Previsto (R$)", side='left'),
            yaxis2=dict(title="Funcionários", overlaying='y', side='right'),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_30d, width='stretch')
        
        # Tabela de 30 dias (com rolagem)
        st.markdown("**Tabela de Escala Completa (30 dias)**")
        st.dataframe(
            df_previsao[['Data', 'Dia_Semana', 'Faturamento_Previsto', 'Clientes_Estimados', 'Funcionarios_Necessarios']].style.format({
                'Data': lambda x: x.strftime('%d/%m/%Y'),
                'Faturamento_Previsto': 'R$ {:.2f}',
                'Clientes_Estimados': '{:.0f}',
            }),
            hide_index=True, width='stretch', height=400
        )