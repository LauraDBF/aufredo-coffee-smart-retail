# app/components/home.py
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import base64
import os
from src.data_loader import load_real_data
from src.customer_analysis import get_top_clients_and_habits

def render():
    # --- ANIMAÇÃO DE ENTRADA (FADE IN) ---
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logo_path = os.path.join(BASE_DIR, "logo-cafeteria-Aufredo.png")
    
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            img_base64 = base64.b64encode(f.read()).decode()
            
        st.markdown(
            f"""
            <style>
                @keyframes fadeInDown {{
                    0% {{ opacity: 0; transform: translateY(-20px); }}
                    100% {{ opacity: 1; transform: translateY(0); }}
                }}
                .animated-header {{
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    gap: 20px;
                    animation: fadeInDown 1.2s ease-out;
                    margin-bottom: 30px;
                    padding: 20px;
                    background: linear-gradient(135deg, #fdfbfb 0%, #ebedee 100%);
                    border-radius: 15px;
                    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
                }}
                .animated-header img {{
                    width: 100px;
                    height: auto;
                }}
                .animated-header h1 {{
                    font-family: 'Arial', sans-serif;
                    color: #6F4E37;
                    font-weight: 800;
                    font-size: 2.5rem;
                    margin: 0;
                }}
            </style>
            
            <div class="animated-header">
                <img src="data:image/png;base64,{img_base64}" alt="Logo Aufredo">
                <h1>Auredo Coffee — Visão Geral</h1>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.title("☕ Auredo Coffee — Visão Geral")
        
    st.markdown("Análise exploratória e monitoramento de vendas baseados nos dados reais.")
    st.divider()

    df = load_real_data()

    if df.empty:
        st.warning("Sem dados para exibir. Verifique o arquivo index_1.csv.")
        return

    # --- FILTRO DE PERÍODO ---
    min_date = df['date'].min().date()
    max_date = df['date'].max().date()
    
    col_data1, col_data2 = st.columns(2)
    start_date = col_data1.date_input("Data de Início", min_date, min_value=min_date, max_value=max_date)
    end_date = col_data2.date_input("Data de Fim", max_date, min_value=min_date, max_value=max_date)
    
    periodo_str = f"{start_date.strftime('%d/%m/%Y')} a {end_date.strftime('%d/%m/%Y')}"
    
    mask = (df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)
    df_filtered = df.loc[mask]

    if df_filtered.empty:
        st.warning("Nenhum dado encontrado para este período.")
        return

    # --- KPIs REAIS ---
    total_vendas = df_filtered['money'].sum()
    ticket_medio = df_filtered['money'].mean()
    total_transacoes = len(df_filtered)

    col1, col2, col3 = st.columns(3)
    col1.metric("Faturamento no Período", f"R$ {total_vendas:,.2f}")
    col2.metric("Ticket Médio", f"R$ {ticket_medio:,.2f}")
    col3.metric("Transações", f"{total_transacoes:,}")

    st.divider()

    # --- GRÁFICO 1: Faturamento Diário ---
    with st.container(border=True):
        st.subheader("Evolução do Faturamento Diário")
        df_diario = df_filtered.groupby('date')['money'].sum().reset_index()
        fig_line = px.area(
            df_diario, x='date', y='money', template="plotly_white",
            color_discrete_sequence=["#6F4E37"]
        )
        fig_line.update_layout(yaxis_title=None, xaxis_title=None)
        st.plotly_chart(fig_line, width='stretch')
        with st.expander("Ver dados brutos (Diário)"):
            st.dataframe(df_diario, width='stretch')
        
        dia_maior = df_diario.loc[df_diario['money'].idxmax()]
        st.success(f"💡 **Insight ({periodo_str}):** O dia com maior faturamento foi **{dia_maior['date'].strftime('%d/%m/%Y')}**, atingindo R$ {dia_maior['money']:,.2f}.")

    st.divider()

    # --- GRÁFICOS 2 e 3 (Top Cafés e Horário de Pico) ---
    col_graf1, col_graf2 = st.columns(2)
    
    with col_graf1:
        with st.container(border=True):
            st.subheader("Top 5 Cafés Mais Vendidos")
            top_cafes = df_filtered['coffee_name'].value_counts().head(5).reset_index()
            top_cafes.columns = ['coffee_name', 'quantidade']
            fig_bar = px.bar(
                top_cafes, x='quantidade', y='coffee_name', orientation='h',
                template="plotly_white", color_discrete_sequence=["#A67B5B"]
            )
            fig_bar.update_layout(yaxis={'categoryorder':'total ascending'}, yaxis_title=None, xaxis_title=None)
            st.plotly_chart(fig_bar, width='stretch')
            
            top1 = top_cafes.iloc[0]
            st.success(f"💡 **Insight ({periodo_str}):** O **{top1['coffee_name']}** é o queridinho, com {top1['quantidade']} vendas.")

    with col_graf2:
        with st.container(border=True):
            st.subheader("Horário de Pico (Transações)")
            vendas_hora = df_filtered.groupby('hour')['money'].count().reset_index()
            vendas_hora.columns = ['hour', 'transacoes']
            fig_hour = px.bar(
                vendas_hora, x='hour', y='transacoes',
                template="plotly_white", color_discrete_sequence=["#D2B48C"]
            )
            fig_hour.update_layout(yaxis_title=None, xaxis_title=None)
            st.plotly_chart(fig_hour, width='stretch')
            
            hora_top = vendas_hora.loc[vendas_hora['transacoes'].idxmax()]
            st.success(f"💡 **Insight ({periodo_str}):** O pico de movimento acontece às **{hora_top['hour']}h**, com {hora_top['transacoes']} transações.")

    st.divider()

    # --- GRÁFICOS 4 e 5 (Pagamento e Vendas por Dia da Semana) ---
    col_graf3, col_graf4 = st.columns(2)

    with col_graf3:
        with st.container(border=True):
            st.subheader("Preferência de Pagamento")
            pagamento_counts = df_filtered['payment_method'].value_counts().reset_index()
            pagamento_counts.columns = ['Metodo', 'Quantidade']
            
            fig_pie = go.Figure(data=[go.Pie(
                labels=pagamento_counts['Metodo'],
                values=pagamento_counts['Quantidade'],
                hole=0.6,
                marker_colors=['#6F4E37', '#D2B48C'],
                textinfo='percent+label', 
                textposition='outside',   
                insidetextorientation='radial',
                textfont=dict(size=14)
            )])

            fig_pie.update_layout(
                template="plotly_white", 
                showlegend=False, 
                margin=dict(l=80, r=80, t=40, b=40)
            )
            st.plotly_chart(fig_pie, width='stretch')
            
            total_transacoes_pag = pagamento_counts['Quantidade'].sum()
            card_count = pagamento_counts[pagamento_counts['Metodo'] == 'Card']['Quantidade'].values[0] if 'Card' in pagamento_counts['Metodo'].values else 0
            pct_card = (card_count / total_transacoes_pag) * 100
            
            st.success(f"💡 **Insight ({periodo_str}):** A esmagadora maioria (**{pct_card:.1f}%**) das transações é feita via cartão. O dinheiro em espécie é raro.")

    with col_graf4:
        with st.container(border=True):
            st.subheader("Faturamento por Dia da Semana")
            
            # Mapeando os dias para PT-BR
            dias_pt = {'Monday': 'Seg', 'Tuesday': 'Ter', 'Wednesday': 'Qua', 'Thursday': 'Qui', 'Friday': 'Sex', 'Saturday': 'Sáb', 'Sunday': 'Dom'}
            df_filtered['dia_pt'] = df_filtered['day_of_week'].map(dias_pt)
            
            # Ordem correta dos dias
            ordem_dias = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom']
            
            vendas_dia = df_filtered.groupby('dia_pt')['money'].sum().reindex(ordem_dias).reset_index()
            
            fig_bar_dias = px.bar(
                vendas_dia, x='dia_pt', y='money', 
                template="plotly_white", color_discrete_sequence=["#8B5A2B"]
            )
            fig_bar_dias.update_layout(yaxis_title="Faturamento (R$)", xaxis_title=None)
            st.plotly_chart(fig_bar_dias, width='stretch')
            
            # Insight do melhor e pior dia
            dia_maior_fat = vendas_dia.loc[vendas_dia['money'].idxmax()]
            dia_menor_fat = vendas_dia.loc[vendas_dia['money'].idxmin()]
            st.success(f"💡 **Insight ({periodo_str}):** O melhor dia foi **{dia_maior_fat['dia_pt']}** (R$ {dia_maior_fat['money']:,.2f}) e o mais fraco foi **{dia_menor_fat['dia_pt']}** (R$ {dia_menor_fat['money']:,.2f}).")

    st.divider()

    # ==========================================
    # PERFIL DOS TOP CLIENTES
    # ==========================================
    st.subheader("👑 Perfil dos Top Clientes (Cartão Fidelidade)")
    st.markdown(f"Análise dos 5 clientes que mais gastaram no período de **{periodo_str}**.")
    
    df_top, cafes_top, horario_top, _ = get_top_clients_and_habits(df_filtered, top_n=5)
    
    if df_top is None:
        st.warning("Nenhuma compra via cartão no período para gerar o perfil do cliente.")
    else:
        with st.container(border=True):
            col_cli1, col_cli2, col_cli3 = st.columns(3)
            
            with col_cli1:
                st.write("**Top 5 Clientes (Gasto Total)**")
                st.dataframe(
                    df_top[['card', 'Total_Gasto']].style.format({"Total_Gasto": "R$ {:.2f}"}),
                    hide_index=True, width='stretch'
                )
                
            with col_cli2:
                st.write("**O que eles mais bebem?**")
                
                cafes_top_sorted = cafes_top.sort_values('quantidade', ascending=True)
                
                fig_cafes_top = px.bar(
                    cafes_top_sorted, 
                    x='quantidade', 
                    y='coffee_name', 
                    orientation='h',
                    template="plotly_white", 
                    color_discrete_sequence=["#8B5A2B"],
                    text='quantidade'
                )
                
                fig_cafes_top.update_traces(textposition='outside')
                fig_cafes_top.update_layout(
                    yaxis_title=None, 
                    xaxis_title=None, 
                    showlegend=False, 
                    height=300,
                    margin=dict(l=140, r=20, t=20, b=20),
                    yaxis=dict(
                        tickmode='array',
                        tickvals=cafes_top_sorted['coffee_name'],
                        ticktext=cafes_top_sorted['coffee_name']
                    )
                )
                st.plotly_chart(fig_cafes_top, width='stretch')
                
            with col_cli3:
                st.write("**Horário de Compra**")
                fig_hora_top = px.line(
                    horario_top, x='hour', y='transacoes', markers=True,
                    template="plotly_white", color_discrete_sequence=["#C19A6B"]
                )
                fig_hora_top.update_layout(yaxis_title=None, xaxis_title=None, showlegend=False, height=250)
                st.plotly_chart(fig_hora_top, width='stretch')
                
            cafe_vip = cafes_top.iloc[0]['coffee_name']
            st.success(f"💡 **Insight ({periodo_str}):** O café preferido dos clientes VIP é o **{cafe_vip}**. Eles costumam comprar principalmente no período da manhã.")