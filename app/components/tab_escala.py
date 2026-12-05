import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import math

def render():
    st.header("📅 Escala e Turnos")
    st.markdown("Dimensione a equipe de trabalho com base na projeção real de demanda e na capacidade de atendimento.")
    
    # --- RECUPERANDO DADOS DA PREVISÃO E ANÁLISE ---
    # O faturamento previsto já foi salvo pela aba de previsão
    total_previsto_30d = st.session_state.get('faturamento_previsto_30d', 0)
    
    # Média diária (baseada no que foi previsto)
    media_diaria_prevista = total_previsto_30d / 30
    
    # Se não houver previsão na sessão, usamos uma estimativa baseada no histórico real
    if media_diaria_prevista == 0:
        from src.data_loader import load_real_data
        df = load_real_data()
        if not df.empty:
            media_diaria_prevista = df.groupby('date')['money'].sum().mean()
        else:
            media_diaria_prevista = 2000.0 # Fallback extremo

    # Ticket médio real da cafeteria (puxado dos dados ou do que está na sessão)
    ticket_medio = st.session_state.get('ticket_medio', 32.0) # Fallback para 32 se não achar

    st.divider()

    # --- PARÂMETROS OPERACIONAIS REAIS ---
    st.subheader("⚙️ Parâmetros da Operação")
    st.caption("Ajuste como sua equipe trabalha no dia a dia para calcularmos a escala.")
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        st.markdown("**Capacidade de Atendimento**")
        # Quantos clientes um funcionário atende por hora
        clientes_por_hora = st.slider(
            "Clientes por Funcionário / Hora", 
            min_value=5, max_value=30, value=15, step=1,
            help="Quantos clientes um barista consegue atender em uma hora sem perder a qualidade?"
        )
        
        # Duração do turno
        horas_turno = st.slider(
            "Duração do Turno (Horas)", 
            min_value=4, max_value=8, value=6, step=1
        )
        
        capacidade_diaria = clientes_por_hora * horas_turno
        
    with col_p2:
        st.markdown("**Sazonalidade e Ticket**")
        ticket_medio = st.number_input(
            "Ticket Médio (R$)", 
            min_value=10.0, value=float(ticket_medio), step=1.0,
            help="Valor médio gasto por cliente. Usado para converter faturamento em clientes."
        )
        
        # Slider para dizer que a sexta/sábado é mais movimentado (sazonalidade semanal)
        fator_fim_semana = st.slider(
            "Aumento de Demanda no Fim de Semana (%)", 
            min_value=0, max_value=100, value=40, step=10,
            help="Historicamente, quanto as vendas de sábado e domingo aumentam em relação à média da semana?"
        )

    st.divider()

    # --- CONSTRUÇÃO DA DEMANDA REAL ---
    st.subheader("📊 Necessidade de Equipe vs Previsão")
    
    # Criando o DataFrame da semana
    dias = ['Segunda', 'Terça', 'Quarta', 'Quinta', 'Sexta', 'Sábado', 'Domingo']
    
    # Simulando a distribuição diária baseada na média (Poderíamos usar o modelo real da previsão aqui)
    # Vamos adicionar o fator de fim de semana para simular o pico
    faturamento_diario = []
    for i, dia in enumerate(dias):
        if i >= 4: # Sexta, Sábado, Domingo
            fator = 1 + (fator_fim_semana / 100)
        else:
            fator = 1.0
        # Ajuste da média diária com o fator de sazonalidade
        faturamento_diario.append(media_diaria_prevista * fator)

    # Calculando o número de clientes e funcionários
    clientes_diarios = [int(fat / ticket_medio) for fat in faturamento_diario]
    funcionarios_necessarios = [math.ceil(clientes / capacidade_diaria) for clientes in clientes_diarios]

    # Criando DataFrame para a tabela e gráfico
    df_escala = pd.DataFrame({
        'Dia': dias,
        'Faturamento Estimado': faturamento_diario,
        'Clientes Estimados': clientes_diarios,
        'Funcionários Necessários': funcionarios_necessarios
    })

    # --- GRÁFICO ---
    with st.container(border=True):
        st.markdown("**Dimensionamento de Equipe por Dia**")
        
        fig_equipe = go.Figure()
        
        # Barras de clientes
        fig_equipe.add_trace(go.Bar(
            x=df_escala['Dia'], y=df_escala['Clientes Estimados'],
            name='Clientes Estimados', marker_color='#D2B48C',
            yaxis='y1'
        ))
        
        # Linha de funcionários necessários
        fig_equipe.add_trace(go.Scatter(
            x=df_escala['Dia'], y=df_escala['Funcionários Necessários'],
            name='Funcionários Necessários', mode='lines+markers',
            line=dict(color='#6F4E37', width=4), marker=dict(size=10),
            yaxis='y2'
        ))
        
        fig_equipe.update_layout(
            template="plotly_white", 
            yaxis=dict(title="Clientes", side='left'),
            yaxis2=dict(title="Funcionários", overlaying='y', side='right'),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_equipe, width='stretch')

    # --- TABELA DE ESCALA ---
    st.subheader("📋 Tabela de Dimensionamento")
    
    with st.container(border=True):
        df_display = df_escala.copy()
        df_display['Faturamento Estimado'] = df_display['Faturamento Estimado'].apply(lambda x: f"R$ {x:,.2f}")
        
        st.dataframe(
            df_display[['Dia', 'Faturamento Estimado', 'Clientes Estimados', 'Funcionários Necessários']],
            hide_index=True,
            width='stretch'
        )
        
        # Insight
        dia_pico = df_escala.loc[df_escala['Funcionários Necessários'].idxmax()]
        st.success(f"💡 **Insight da Escala:** Com a capacidade de **{clientes_por_hora} clientes/hora**, o dia **{dia_pico['Dia']}** vai precisar de **{int(dia_pico['Funcionários Necessários'])} funcionários** para atender a demanda.")