import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def render():
    st.header("💰 Planejamento Tributário e Fiscal")
    st.markdown("Faça simulações indicativas com alíquotas e custos informados pelo usuário.")
    st.warning(
        "Esta tela não calcula tributos oficiais: alíquotas, anexos, faixas e deduções dependem "
        "do enquadramento fiscal e devem ser validados com um profissional contábil."
    )
    
    st.divider()

    # --- INTEGRAÇÃO: PUXANDO O FATURAMENTO DA PREVISÃO ---
    forecast_revenue = st.session_state.get("faturamento_previsto_30d")
    faturamento_padrao = forecast_revenue if forecast_revenue is not None else 0.0
    
    st.subheader("⚖️ Comparador de Regimes Tributários")
    if forecast_revenue is None:
        st.info("Sem previsão atual disponível. Informe manualmente o faturamento para simular os cenários.")
    else:
        st.caption("O valor foi preenchido com a previsão disponível para os próximos 30 dias e pode ser ajustado.")
    
    col_sim1, col_sim2 = st.columns(2)
    
    with col_sim1:
        faturamento_mensal = st.number_input(
            "Faturamento Previsto (R$)", 
            min_value=0.0,
            value=float(faturamento_padrao), 
            step=1000.0,
            format="%.2f"
        )
        custos_operacionais = st.number_input(
            "Custos Operacionais (R$)", min_value=0.0, value=0.0, step=1000.0
        )
        
    with col_sim2:
        aliquota_simples = st.number_input(
            "Alíquota efetiva simulada — regime A (%)",
            min_value=0.0,
            max_value=100.0,
            value=6.0,
            step=0.5,
        ) / 100
        aliquota_presumido = st.number_input(
            "Alíquota efetiva simulada — regime B (%)",
            min_value=0.0,
            max_value=100.0,
            value=13.3,
            step=0.5,
        ) / 100
        
        imposto_simples = faturamento_mensal * aliquota_simples
        lucro_simples = faturamento_mensal - custos_operacionais - imposto_simples
        
        imposto_presumido = faturamento_mensal * aliquota_presumido
        lucro_presumido = faturamento_mensal - custos_operacionais - imposto_presumido
        
        # Gráfico comparativo
        dados = pd.DataFrame({
            'Regime': ['Simples Nacional', 'Lucro Presumido'],
            'Imposto (R$)': [imposto_simples, imposto_presumido],
            'Lucro Líquido (R$)': [lucro_simples, lucro_presumido]
        })
        
        fig = px.bar(
            dados, x='Regime', y=['Imposto (R$)', 'Lucro Líquido (R$)'], barmode='group',
            title="Comparativo: Imposto vs. Lucro Líquido",
            color_discrete_sequence=['#D9534F', '#5CB85C']
        )
        fig.update_layout(template="plotly_white", legend_title_text='')
        st.plotly_chart(fig, width='stretch')

    st.divider()

    # --- SIMULADOR DE BREAK-EVEN ---
    st.subheader("📉 Ponto de Equilíbrio (Break-even)")
    st.caption("Descubra qual é o faturamento mínimo necessário para cobrir custos e impostos (usando o regime de 6%).")
    
    margem_liquida = st.number_input(
        "Margem líquida estimada (%)",
        min_value=1.0,
        max_value=100.0,
        value=20.0,
        step=1.0,
    ) / 100
    break_even = custos_operacionais / margem_liquida
    
    col_be1, col_be2 = st.columns(2)
    col_be1.metric("Faturamento Mínimo para Lucro", f"R$ {break_even:,.2f}")
    col_be2.metric("Faturamento Atual (Previsto)", f"R$ {faturamento_mensal:,.2f}")
    
    if custos_operacionais == 0:
        st.info("Informe custos operacionais para calcular margem de segurança; com custo zero, o ponto de equilíbrio é R$ 0,00.")
    elif faturamento_mensal < break_even:
        st.warning(f"⚠️ **Atenção!** Seu faturamento previsto está abaixo do ponto de equilíbrio. Você está operando no prejuízo.")
    else:
        margem_seguranca = ((faturamento_mensal / break_even) - 1) * 100
        st.success(f"✅ **Bom trabalho!** Seu faturamento está **{margem_seguranca:.1f}%** acima do ponto de equilíbrio. Margem de segurança saudável!")