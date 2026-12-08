# app/components/tab_estoque.py
import streamlit as st
import pandas as pd
import plotly.express as px
from src.model_trainer import calcular_necessidade_estoque, predict_stock, BOM_CAFES

def render():
    st.header("📦 Gestão de Estoque Inteligente")
    st.markdown("Simule o consumo de insumos a partir de quantidades informadas manualmente.")
    st.warning(
        "O modelo atual prevê valor monetário, não unidades por produto. "
        "Esta aba é uma simulação manual e não deve ser interpretada como previsão operacional."
    )
    
    st.divider()
    
    st.subheader("📊 Cenário manual de vendas (próximos 30 dias)")
    st.caption("Informe uma hipótese de quantidade por produto; não há dados de unidades vendidas no CSV.")

    previsao_vendas = pd.DataFrame({
        "coffee_name": list(BOM_CAFES),
        "quantidade": [0] * len(BOM_CAFES),
    })
    
    previsao_vendas_edit = st.data_editor(
        previsao_vendas,
        column_config={
            "coffee_name": "Café",
            "quantidade": st.column_config.NumberColumn("Vendas Previstas", min_value=0, step=1)
        },
        hide_index=True,
        width='stretch'
    )
    
    st.divider()
    
    # --- 2. CÁLCULO DE INSUMOS NECESSÁRIOS ---
    st.subheader("🧾 Necessidade de Insumos para o Período")
    
    necessidade = calcular_necessidade_estoque(previsao_vendas_edit)
    
    with st.container(border=True):
        col_need1, col_need2, col_need3, col_need4, col_need5 = st.columns(5)
        col_need1.metric("Café", f"{necessidade['Café (kg)'][0]} kg")
        col_need2.metric("Leite", f"{necessidade['Leite (L)'][0]} L")
        col_need3.metric("Açúcar", f"{necessidade['Açúcar (kg)'][0]} kg")
        col_need4.metric("Copos", f"{int(necessidade['Copos'][0])} un")
        col_need5.metric("Tampas", f"{int(necessidade['Tampas'][0])} un")
        
        st.info("💡 **Insight:** Esses valores representam o consumo estimado de insumos para o período de 30 dias com base na previsão de vendas.")
    
    st.divider()
    
    # --- 3. PONTO DE PEDIDO (LEAD TIME E ESTOQUE DE SEGURANÇA) ---
    st.subheader("⚠️ Gestão de Ponto de Pedido (Lead Time)")
    st.markdown("Informe o estoque atual e o tempo de entrega do fornecedor para calcular o ponto de pedido.")
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        st.markdown("**Estoque Atual (Insumos)**")
        estoque_cafe = st.number_input("Café em Estoque (kg)", min_value=0.0, value=0.0, step=1.0)
        estoque_leite = st.number_input("Leite em Estoque (L)", min_value=0.0, value=0.0, step=1.0)
        estoque_acucar = st.number_input("Açúcar em Estoque (kg)", min_value=0.0, value=0.0, step=0.5)
    
    with col_p2:
        st.markdown("**Parâmetros do Fornecedor**")
        lead_time_dias = st.number_input("Lead Time de Entrega (dias)", min_value=1, value=7, step=1)
        safety_stock_pct = st.slider("Margem de Segurança (%)", min_value=10, max_value=50, value=20, step=5)
    
    # Demanda e segurança são expressas nas mesmas unidades dos insumos.
    demanda_diaria_cafe = necessidade['Café (kg)'][0] / 30
    demanda_diaria_leite = necessidade['Leite (L)'][0] / 30
    demanda_diaria_acucar = necessidade['Açúcar (kg)'][0] / 30
    stock_cafe = predict_stock(
        demanda_diaria_cafe, lead_time_dias,
        demanda_diaria_cafe * lead_time_dias * safety_stock_pct / 100, estoque_cafe,
    )
    stock_leite = predict_stock(
        demanda_diaria_leite, lead_time_dias,
        demanda_diaria_leite * lead_time_dias * safety_stock_pct / 100, estoque_leite,
    )
    stock_acucar = predict_stock(
        demanda_diaria_acucar, lead_time_dias,
        demanda_diaria_acucar * lead_time_dias * safety_stock_pct / 100, estoque_acucar,
    )
    
    st.markdown("#### 🚨 Alertas de Compra")
    col_alert1, col_alert2, col_alert3 = st.columns(3)
    
    with col_alert1:
        st.metric("Ponto de Pedido - Café", f"{round(stock_cafe['reorder_point'], 2)} kg")
        if stock_cafe["alert"]:
            st.error(f"🔴 Cenário abaixo do ponto de pedido. Repor {round(stock_cafe['order_quantity'], 2)} kg")
        else:
            st.success("🟢 Estoque OK")
    
    with col_alert2:
        st.metric("Ponto de Pedido - Leite", f"{round(stock_leite['reorder_point'], 2)} L")
        if stock_leite["alert"]:
            st.error(f"🔴 Cenário abaixo do ponto de pedido. Repor {round(stock_leite['order_quantity'], 2)} L")
        else:
            st.success("🟢 Estoque OK")
    
    with col_alert3:
        st.metric("Ponto de Pedido - Açúcar", f"{round(stock_acucar['reorder_point'], 2)} kg")
        if stock_acucar["alert"]:
            st.error(f"🔴 Cenário abaixo do ponto de pedido. Repor {round(stock_acucar['order_quantity'], 2)} kg")
        else:
            st.success("🟢 Estoque OK")
    
    st.divider()
    
    # --- 4. GRÁFICO DE CONSUMO POR PRODUTO ---
    st.subheader("📈 Distribuição do Consumo de Insumos por Produto")
    
    dados_grafico = []
    for _, row in previsao_vendas_edit.iterrows():
        cafe = row['coffee_name']
        qtd = row['quantidade']
        if cafe in BOM_CAFES:
            dados_grafico.append({
                'Café': cafe,
                'Café (kg)': (BOM_CAFES[cafe]['cafe'] * qtd) / 1000,
                'Leite (L)': (BOM_CAFES[cafe]['leite'] * qtd) / 1000
            })
    
    df_grafico = pd.DataFrame(dados_grafico)
    
    fig = px.bar(
        df_grafico, 
        x='Café', 
        y=['Café (kg)', 'Leite (L)'], 
        title="Consumo de Insumos por Tipo de Café",
        barmode='group',
        color_discrete_sequence=['#6F4E37', '#D2B48C']
    )
    fig.update_layout(template="plotly_white", yaxis_title="Quantidade", xaxis_title=None)
    st.plotly_chart(fig, width='stretch')
    
    st.info("💡 **Insight:** O Latte e o Cappuccino são os que mais consomem leite. O Americano puxa mais café. Ajuste o estoque de acordo com o mix de vendas.")