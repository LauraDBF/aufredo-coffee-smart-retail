import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def render():
    st.header("💰 Planejamento Tributário e Fiscal")
    st.markdown("Simule regimes, entenda o impacto dos impostos e planeje o fluxo de caixa.")
    
    st.divider()

    # --- INTEGRAÇÃO: PUXANDO O FATURAMENTO DA PREVISÃO ---
    faturamento_padrao = st.session_state.get('faturamento_previsto_30d', 50000.0)
    
    st.subheader("⚖️ Comparador de Regimes Tributários")
    st.caption("💡 **Insight:** O valor abaixo foi preenchido automaticamente com base na sua previsão de faturamento para os próximos 30 dias. Você pode ajustá-lo se quiser.")
    
    col_sim1, col_sim2 = st.columns(2)
    
    with col_sim1:
        faturamento_mensal = st.number_input(
            "Faturamento Previsto (R$)", 
            value=float(faturamento_padrao), 
            step=1000.0,
            format="%.2f"
        )
        custos_operacionais = st.number_input("Custos Operacionais (R$)", value=20000.0, step=1000.0)
        
    with col_sim2:
        # Exemplo simplificado de alíquotas
        aliquota_simples = 0.06 # 6% (Anexo I - Comércio)
        aliquota_presumido = 0.133 # 13.3% (IRPJ + CSLL + PIS + COFINS + ISS)
        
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
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # --- SIMULADOR DE BREAK-EVEN ---
    st.subheader("📉 Ponto de Equilíbrio (Break-even)")
    st.caption("Descubra qual é o faturamento mínimo necessário para cobrir custos e impostos (usando o regime de 6%).")
    
    margem_liquida = 0.20 # Supondo 20% de margem
    break_even = custos_operacionais / margem_liquida 
    
    col_be1, col_be2 = st.columns(2)
    col_be1.metric("Faturamento Mínimo para Lucro", f"R$ {break_even:,.2f}")
    col_be2.metric("Faturamento Atual (Previsto)", f"R$ {faturamento_mensal:,.2f}")
    
    if faturamento_mensal < break_even:
        st.warning(f"⚠️ **Atenção!** Seu faturamento previsto está abaixo do ponto de equilíbrio. Você está operando no prejuízo.")
    else:
        margem_seguranca = ((faturamento_mensal / break_even) - 1) * 100
        st.success(f"✅ **Bom trabalho!** Seu faturamento está **{margem_seguranca:.1f}%** acima do ponto de equilíbrio. Margem de segurança saudável!")