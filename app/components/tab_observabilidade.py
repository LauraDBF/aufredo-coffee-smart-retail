import streamlit as st
import pandas as pd
import sqlite3
from src.observability_db import DB_PATH, init_db
from src.model_trainer import promote_model_to_production

def render():
    init_db()
    st.header("🏛️ Observabilidade de Modelos")
    st.markdown("Monitore o desempenho, promova o modelo campeão ou faça rollback para versões anteriores.")
    
    conn = sqlite3.connect(DB_PATH)
    
    # --- 1. MODELO EM PRODUÇÃO ---
    st.subheader("🟢 Modelo em Produção")
    query_prod = "SELECT * FROM training_runs WHERE status = 'production' ORDER BY timestamp DESC LIMIT 1"
    df_prod = pd.read_sql_query(query_prod, conn)
    
    if df_prod.empty:
        st.warning("Nenhum modelo está marcado como 'production' no banco.")
    else:
        prod = df_prod.iloc[0]
        col_prod1, col_prod2, col_prod3, col_prod4 = st.columns(4)
        col_prod1.metric("Modelo", prod['model_name'])
        col_prod2.metric("MAE", prod['mae'])
        col_prod3.metric("RMSE", prod['rmse'])
        col_prod4.metric("R²", prod['r2'])
        st.info(f"Promovido em: {prod['timestamp']} | Parâmetros: {prod['params']}")

    st.divider()
    
    # --- 2. HISTÓRICO DE TREINAMENTOS ---
    st.subheader("📜 Histórico de Treinamentos (Candidatos)")
    query_all = "SELECT id, timestamp, model_name, mae, rmse, r2, status FROM training_runs ORDER BY timestamp DESC"
    df_runs = pd.read_sql_query(query_all, conn)
    
    if df_runs.empty:
        st.info("Nenhum treinamento registrado ainda. Vá para a aba Laboratório e treine alguns modelos.")
    else:
        with st.container(border=True):
            st.dataframe(df_runs.style.highlight_max(subset=['r2'], color='#D2B48C'), hide_index=True, width='stretch')
            
            st.markdown("#### Ações")
            modelos_candidatos = df_runs[df_runs['status'] == 'candidate']
            
            if not modelos_candidatos.empty:
                # Cria as opções com ID para evitar duplicatas
                opcoes = [f"{row['model_name']} (R²: {row['r2']}) - ID: {row['id']}" for _, row in modelos_candidatos.iterrows()]
                modelo_escolhido_str = st.selectbox("Selecione um modelo candidato para promover a Produção:", opcoes, key="select_promocao")
                
                # O KEY ÚNICO AQUI RESOLVE O ERRO DO STREAMLIT
                if st.button("🚀 Promover para Produção", type="primary", width='stretch', key="btn_promover_prod"):
                    id_escolhido = int(modelo_escolhido_str.split("ID: ")[1])
                    linha_escolhida = df_runs[df_runs['id'] == id_escolhido].iloc[0]
                    nome_modelo = linha_escolhida['model_name']
                    
                    if 'trained_models' in st.session_state and nome_modelo in st.session_state['trained_models']:
                        modelo_obj = st.session_state['trained_models'][nome_modelo]
                        metricas = {'r2': linha_escolhida['r2'], 'mae': linha_escolhida['mae'], 'rmse': linha_escolhida['rmse']}
                        
                        sucesso = promote_model_to_production(modelo_obj, nome_modelo, id_escolhido, metricas)
                        
                        if sucesso:
                            st.success(f"Modelo {nome_modelo} promovido para produção com sucesso!")
                            # Limpa o modelo antigo da memória para forçar o main.py a recarregar
                            if 'model' in st.session_state:
                                del st.session_state['model']
                            st.session_state.model_loaded = False
                            st.rerun()
                    else:
                        st.error("O objeto do modelo não está na memória. Por favor, treine o modelo novamente no Laboratório antes de promovê-lo.")
            else:
                st.info("Nenhum modelo novo na fila. Treine novos modelos no Laboratório.")
                
    st.divider()
    
    # --- 3. LOG DE AUDITORIA ---
    st.subheader("📋 Log de Auditoria")
    query_log = """
        SELECT p.timestamp, p.action, t.model_name, t.r2 
        FROM model_promotions p
        JOIN training_runs t ON p.run_id = t.id
        ORDER BY p.timestamp DESC
    """
    df_log = pd.read_sql_query(query_log, conn)
    if not df_log.empty:
        st.dataframe(df_log, hide_index=True, width='stretch')
    else:
        st.info("Nenhuma ação de promoção ou rollback registrada ainda.")
        
    conn.close()