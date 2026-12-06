# app/components/tab_estoque.py
import streamlit as st
import pandas as pd
import numpy as np

def render():
    st.header("📦 Gestão de Estoque e Reposição")
    st.markdown("Cálculo de ponto de pedido baseado na demanda prevista e lead time.")

    # --- Dados de Estoque (AJUSTE AQUI puxando do seu banco) ---
    # Exemplo de DataFrame com itens
    df_estoque = pd.DataFrame({
        'Item': ['Café Expresso 500g', 'Café Coado 250g', 'Cápsula Intensa', 'Cápsula Suave'],
        'Estoque Atual': [45, 120, 300, 50],
        'Demanda Diária Prevista': [10, 5, 20, 15],
        'Lead Time (dias)': [3, 3, 7, 7],
        'Estoque Segurança': [10, 10, 20, 20]
    })

    # --- Lógica de Ponto de Pedido (P1.8) ---
    df_estoque['Ponto de Pedido'] = (
        df_estoque['Demanda Diária Prevista'] * df_estoque['Lead Time (dias)']
    ) + df_estoque['Estoque Segurança']

    # --- Lógica de Alerta (P1.9) ---
    # XX%: vamos considerar que o alerta dispara se o estoque atual for menor que o ponto de pedido
    df_estoque['Status'] = np.where(
        df_estoque['Estoque Atual'] <= df_estoque['Ponto de Pedido'], 
        '🔴 Repor', 
        '🟢 OK'
    )

    # --- Exibição ---
    st.subheader("Status do Estoque por Item")
    
    # Filtro simples
    filtro = st.radio("Filtrar por status:", ["Todos", "🔴 Repor", "🟢 OK"], horizontal=True)
    
    if filtro != "Todos":
        df_exibicao = df_estoque[df_estoque['Status'] == filtro]
    else:
        df_exibicao = df_estoque

    if df_exibicao.empty:
        st.info("Nenhum item encontrado com este filtro.")
    else:
        # Exibe a tabela com formatação condicional
        st.dataframe(
            df_exibicao.style.apply(
                lambda row: ['background-color: #ffcccc' if row['Status'] == '🔴 Repor' else '' for _ in row],
                axis=1
            ).format({
                'Demanda Diária Prevista': '{:.0f}',
                'Ponto de Pedido': '{:.0f}',
                'Estoque Segurança': '{:.0f}'
            }), 
            width='stretch'
        )
    
    # --- Alertas de Log (P1.9) ---
    st.subheader("Log de Alertas")
    itens_para_repor = df_estoque[df_estoque['Status'] == '🔴 Repor']
    
    if not itens_para_repor.empty:
        for _, row in itens_para_repor.iterrows():
            st.error(f"🚨 ALERTA: **{row['Item']}** atingiu nível crítico! Estoque atual: {row['Estoque Atual']} | Ponto de Pedido: {row['Ponto de Pedido']:.0f}")
    else:
        st.success("✅ Todos os itens estão em nível seguro de estoque.")