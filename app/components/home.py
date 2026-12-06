# app/components/home.py
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.data_loader import load_real_data
from src.customer_analysis import get_top_clients_and_habits

def render():
    st.title("☕ Aufredo Coffee — Visão Geral")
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
        
        # Insight Dinâmico
        dia_maior = df_diario.loc[df_diario['money'].idxmax()]
        st.success(f"💡 **Insight:** O dia com maior faturamento no período foi **{dia_maior['date'].strftime('%d/%m/%Y')}**, atingindo R$ {dia_maior['money']:,.2f}.")

    # --- GRÁFICOS 2 e 3 ---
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
            st.success(f"💡 **Insight:** O **{top1['coffee_name']}** é o queridinho, com {top1['quantidade']} vendas no período.")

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
            st.success(f"💡 **Insight:** O pico de movimento acontece às **{hora_top['hour']}h**, com {hora_top['transacoes']} transações.")

    # --- PREFERÊNCIA DE PAGAMENTO ---
    with st.container(border=True):
        st.subheader("Preferência de Pagamento")
        pagamento_counts = df_filtered['payment_method'].value_counts().reset_index()
        pagamento_counts.columns = ['Metodo', 'Quantidade']
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=pagamento_counts['Metodo'],
            values=pagamento_counts['Quantidade'],
            hole=0.6,
            marker_colors=['#6F4E37', '#D2B48C'],
            textinfo='label+percent',
            insidetextorientation='radial',
            textfont=dict(size=14, color='white')
        )])

        total = pagamento_counts['Quantidade'].sum()
        for i, row in pagamento_counts.iterrows():
            pct = (row['Quantidade'] / total) * 100
            if pct < 5:
                fig_pie.add_annotation(
                    text=f"{row['Metodo']}<br>{pct:.1f}%",
                    x=1.3, y=0.5, showarrow=True, arrowhead=1, ax=40, ay=0, 
                    arrowcolor="#6F4E37", font=dict(size=13, color="#333")
                )

        fig_pie.update_layout(template="plotly_white", showlegend=False, margin=dict(l=50, r=100, t=50, b=50))
        st.plotly_chart(fig_pie, width='stretch')
        
        pct_card = (pagamento_counts[pagamento_counts['Metodo'] == 'Card']['Quantidade'].values[0] / total) * 100
        st.success(f"💡 **Insight:** A esmagadora maioria (**{pct_card:.1f}%**) das transações é feita via cartão. O dinheiro em espécie é raro.")

    st.divider()

    # ==========================================
    # NOVA SEÇÃO: PERFIL DOS TOP CLIENTES
    # ==========================================
    st.subheader("👑 Perfil dos Top Clientes (Cartão Fidelidade)")
    st.markdown("Análise dos 5 clientes que mais gastaram no período selecionado.")
    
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
                
                # Ordena os dados para a barra maior ficar em cima
                cafes_top_sorted = cafes_top.sort_values('quantidade', ascending=True)
                
                fig_cafes_top = px.bar(
                    cafes_top_sorted, 
                    x='quantidade', 
                    y='coffee_name', 
                    orientation='h',
                    template="plotly_white", 
                    color_discrete_sequence=["#8B5A2B"],
                    text='quantidade' # Adiciona o número na ponta da barra
                )
                
                # Correções para não bugar no zoom
                fig_cafes_top.update_traces(textposition='outside')
                fig_cafes_top.update_layout(
                    yaxis_title=None, 
                    xaxis_title=None, 
                    showlegend=False, 
                    height=300,
                    margin=dict(l=140, r=20, t=20, b=20), # Aumenta a margem esquerda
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
                
            # Insight dos VIPs
            cafe_vip = cafes_top.iloc[0]['coffee_name']
            st.success(f"💡 **Insight:** O café preferido dos clientes VIP é o **{cafe_vip}**. Eles costumam comprar principalmente no período da manhã.")