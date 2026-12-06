# app/components/tab_analise.py
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.data_loader import load_real_data

def render():
    st.header("🔬 Análise Profunda de Comportamento")
    st.markdown("Insights extraídos dos dados para tomada de decisão rápida.")
    
    df = load_real_data()
    if df.empty:
        st.warning("Sem dados.")
        return

    df['month_year'] = df['date'].dt.strftime('%Y-%m')

    paleta_cafes = ['#6F4E37', '#A67B5B', '#D2B48C', '#C19A6B', '#8B5A2B']

    # ==========================================
    # BLOCO 1: DIAS DA SEMANA E HORÁRIOS
    # ==========================================
    st.subheader("Quando a cafeteria vende mais?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        with st.container(border=True):
            ordem_dias = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dias_pt = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom']
            
            vendas_dia = df.groupby('day_of_week')['money'].sum().reindex(ordem_dias).reset_index()
            vendas_dia['dia_pt'] = dias_pt
            
            fig_dias = px.bar(
                vendas_dia, x='dia_pt', y='money', 
                title="Faturamento por Dia da Semana",
                template="plotly_white", color_discrete_sequence=["#6F4E37"]
            )
            fig_dias.update_layout(yaxis_title=None, xaxis_title=None)
            st.plotly_chart(fig_dias, width='stretch')
            
            with st.expander("Ver dados brutos (Dias)"):
                st.dataframe(vendas_dia[['dia_pt', 'money']], width='stretch')
            
            # Insight Dinâmico
            dia_top = vendas_dia.loc[vendas_dia['money'].idxmax()]
            dia_pior = vendas_dia.loc[vendas_dia['money'].idxmin()]
            st.success(f"💡 **Insight:** O melhor dia é **{dia_top['dia_pt']}** (R$ {dia_top['money']:,.0f}) e o mais fraco é **{dia_pior['dia_pt']}** (R$ {dia_pior['money']:,.0f}).")

    with col2:
        with st.container(border=True):
            df['day_of_week_pt'] = df['day_of_week'].map(dict(zip(ordem_dias, dias_pt)))
            pivot = df.pivot_table(index='day_of_week_pt', columns='hour', values='money', aggfunc='count').reindex(dias_pt)
            
            fig_heat = px.imshow(
                pivot, 
                labels=dict(x="Hora", y="Dia", color="Vendas"),
                title="Mapa de Calor: Hora x Dia",
                template="plotly_white",
                color_continuous_scale="Oranges"
            )
            fig_heat.update_layout(yaxis_title=None, xaxis_title=None)
            st.plotly_chart(fig_heat, width='stretch')
            
            with st.expander("Ver dados brutos (Heatmap)"):
                st.dataframe(pivot, width='stretch')
            
            # Insight Dinâmico (Encontra o bloco mais escuro do Heatmap)
            max_idx = pivot.stack().idxmax()
            hora_top, dia_top_heat = max_idx
            st.success(f"💡 **Insight:** O maior fluxo de pessoas ocorre na **{dia_top_heat}** por volta das **{hora_top}h**.")

    st.divider()

    # ==========================================
    # BLOCO 2: EVOLUÇÃO DO TOP 5
    # ==========================================
    st.subheader("Os cafés mais amados mudam com o tempo?")
    
    with st.container(border=True):
        top5_geral = df['coffee_name'].value_counts().head(5).index.tolist()
        df_top5 = df[df['coffee_name'].isin(top5_geral)]
        evolucao_top5 = df_top5.groupby(['month_year', 'coffee_name']).size().reset_index(name='quantidade')
        
        fig_evolucao = px.line(
            evolucao_top5, 
            x='month_year', 
            y='quantidade', 
            color='coffee_name',
            markers=True,
            title="Evolução de Vendas do Top 5 Cafés (Mensal)",
            template="plotly_white",
            color_discrete_sequence=paleta_cafes
        )
        st.plotly_chart(fig_evolucao, width='stretch')
        
        with st.expander("Ver dados brutos (Top 5 Mensal)"):
            st.dataframe(evolucao_top5, width='stretch')
        
        # Insight Dinâmico
        ultimo_mes = df['month_year'].max()
        top_ultimo_mes = evolucao_top5[evolucao_top5['month_year'] == ultimo_mes].sort_values('quantidade', ascending=False).iloc[0]
        st.success(f"💡 **Insight:** No último mês registrado ({ultimo_mes}), o campeão de vendas foi o **{top_ultimo_mes['coffee_name']}** com {top_ultimo_mes['quantidade']} vendas.")

    st.divider()

    # ==========================================
    # BLOCO 3: HORÁRIO DE PICO POR MÊS
    # ==========================================
    st.subheader("Análise de Horário de Pico Mês a Mês")
    
    with st.container(border=True):
        pico_por_mes = df.groupby(['month_year', 'hour']).size().reset_index(name='vendas')
        idx = pico_por_mes.groupby('month_year')['vendas'].idxmax()
        pico_max = pico_por_mes.loc[idx]
        
        fig_pico = px.bar(
            pico_max, 
            x='month_year', 
            y='hour', 
            text='hour',
            title="Hora de Maior Movimento por Mês",
            template="plotly_white",
            color_discrete_sequence=["#A67B5B"]
        )
        fig_pico.update_traces(texttemplate='%{text}h', textposition='outside')
        fig_pico.update_yaxes(dtick=1, title=None)
        fig_pico.update_layout(xaxis_title=None)
        st.plotly_chart(fig_pico, width='stretch')
        
        with st.expander("Ver dados brutos (Pico por Mês)"):
            st.dataframe(pico_max, width='stretch')
            
        # Insight Dinâmico
        primeiro_pico = pico_max.iloc[0]
        ultimo_pico = pico_max.iloc[-1]
        
        # Verifica se o horário mudou do primeiro para o último mês
        if primeiro_pico['hour'] != ultimo_pico['hour']:
            st.success(f"💡 **Insight:** O horário de pico **mudou**! No início era às **{primeiro_pico['hour']}h** e no último mês passou a ser às **{ultimo_pico['hour']}h**.")
        else:
            st.success(f"💡 **Insight:** O horário de pico é muito **estável** e se mantém às **{ultimo_pico['hour']}h** ao longo dos meses.")