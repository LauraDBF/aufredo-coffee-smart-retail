import streamlit as st
import pandas as pd
import sqlite3
import os
import joblib
import json
from src.observability_db import DB_PATH, init_db
from src.model_trainer import promote_model_to_production, PRD_DIR, OLD_DIR

def render():
    init_db()
    st.header("🏛️ Observabilidade de Modelos")
    st.markdown("Monitore o desempenho, promova o modelo campeão ou faça rollback para versões anteriores.")
    
    conn = sqlite3.connect(DB_PATH)
    
    # --- 1. MODELO EM PRODUÇÃO ---
    st.subheader("🟢 Modelo em Produção Atual")
    query_prod = "SELECT * FROM training_runs WHERE status = 'production' ORDER BY timestamp DESC LIMIT 1"
    df_prod = pd.read_sql_query(query_prod, conn)
    
    if df_prod.empty:
        st.warning("Nenhum modelo marcado como 'production' no banco.")
    else:
        prod = df_prod.iloc[0]
        col_prod1, col_prod2, col_prod3, col_prod4 = st.columns(4)
        col_prod1.metric("Modelo", prod['model_name'])
        col_prod2.metric("MAE", prod['mae'])
        col_prod3.metric("RMSE", prod['rmse'])
        col_prod4.metric("R²", prod['r2'])
        st.info(f"Promovido em: {prod['timestamp']} | Parâmetros: {prod['params']}")

    st.divider()
    
    # --- 2. HISTÓRICO DE TREINAMENTOS (CANDIDATOS) ---
    st.subheader("📜 Histórico de Treinamentos (Candidatos)")
    
    # Query buscando a coluna 'params' explicitamente
    query_all = "SELECT id, timestamp, model_name, granularity, mae, rmse, r2, training_time_seconds, params, status FROM training_runs ORDER BY timestamp DESC"    
    df_runs = pd.read_sql_query(query_all, conn)
    
    if df_runs.empty:
        st.info("Nenhum treinamento registrado ainda.")
    else:
        with st.container(border=True):
            df_display = df_runs.copy()
            
            # Formata o tempo
            if 'training_time_seconds' in df_display.columns:
                df_display['training_time_seconds'] = df_display['training_time_seconds'].apply(lambda x: f"{x:.2f}s" if pd.notnull(x) else "N/A")
            
            st.dataframe(
                df_display.style.highlight_max(subset=['r2'], color='#D2B48C'), 
                hide_index=True, 
                width='stretch'
            )
            
            st.markdown("#### Ações")
            modelos_candidatos = df_runs[df_runs['status'] == 'candidate']
            
            if not modelos_candidatos.empty:
                opcoes = [f"{row['model_name']} (R²: {row['r2']}) - ID: {row['id']}" for _, row in modelos_candidatos.iterrows()]
                modelo_escolhido_str = st.selectbox("Selecione um modelo candidato para promover a Produção:", opcoes, key="select_promocao")
                
                if st.button("🚀 Promover para Produção", type="primary", width='stretch', key="btn_promover_prod"):
                    id_escolhido = int(modelo_escolhido_str.split("ID: ")[1])
                    linha_escolhida = df_runs[df_runs['id'] == id_escolhido].iloc[0]
                    nome_modelo = linha_escolhida['model_name']
                    
                    if 'trained_models' in st.session_state and nome_modelo in st.session_state['trained_models']:
                        modelo_obj = st.session_state['trained_models'][nome_modelo]
                        metricas = {'r2': linha_escolhida['r2'], 'mae': linha_escolhida['mae'], 'rmse': linha_escolhida['rmse']}
                        
                        sucesso = promote_model_to_production(modelo_obj, nome_modelo, id_escolhido, metricas)
                        
                        if sucesso:
                            st.success(f"Modelo {nome_modelo} promovido com sucesso!")
                            st.rerun()
                    else:
                        st.error("O modelo não está na memória. Treine-o novamente no Laboratório.")
            else:
                st.info("Nenhum modelo novo na fila.")
                
    st.divider()
    
    # --- 3. ROLLBACK (NOVO: VOLTAR PARA VERSÕES ANTIGAS) ---
    st.subheader("⏪ Rollback (Restaurar Versões Anteriores)")
    st.markdown("Se o modelo em produção estiver performando mal, você pode voltar para uma versão anterior que estava na pasta `old`.")
    
    # Lista todos os arquivos .pkl na pasta OLD_DIR
    if os.path.exists(OLD_DIR):
        arquivos_old = [f for f in os.listdir(OLD_DIR) if f.endswith('.pkl')]
        
        if not arquivos_old:
            st.info("Nenhuma versão anterior encontrada na pasta `old/`.")
        else:
            with st.container(border=True):
                modelo_antigo = st.selectbox("Selecione um modelo antigo para restaurar:", arquivos_old)
                
                if st.button("⏪ Fazer Rollback para este Modelo", type="primary", width='stretch', key="btn_rollback"):
                    try:
                        # Carrega o modelo antigo
                        caminho_modelo_antigo = os.path.join(OLD_DIR, modelo_antigo)
                        model_obj = joblib.load(caminho_modelo_antigo)
                        
                        # Extrai o nome do modelo (ex: production_model_20261206_...pkl)
                        # Por padrão, assumimos que o nome é o mesmo do arquivo
                        nome_modelo_rollback = "Rollback de Produção"
                        
                        # Move o modelo ATUAL (ruim) para a pasta old (para manter o histórico)
                        prod_filepath = os.path.join(PRD_DIR, "production_model.pkl")
                        if os.path.exists(prod_filepath):
                            import shutil
                            from datetime import datetime
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            backup_path = os.path.join(OLD_DIR, f"rollback_backup_{timestamp}.pkl")
                            shutil.move(prod_filepath, backup_path)
                        
                        # Copia o modelo antigo de volta para a pasta prd
                        import shutil
                        shutil.copy(caminho_modelo_antigo, prod_filepath)
                        
                        # Atualiza o banco de dados
                        conn = sqlite3.connect(DB_PATH)
                        cursor = conn.cursor()
                        
                        # Atualiza o status dos modelos
                        cursor.execute("UPDATE training_runs SET status = 'archived' WHERE status = 'production'")
                        
                        # Registra a ação de rollback no log
                        cursor.execute("""
                            INSERT INTO model_promotions (timestamp, run_id, action) 
                            VALUES (datetime('now', 'localtime'), 0, 'rollback')
                        """)
                        conn.commit()
                        conn.close()
                        
                        st.success(f"Rollback realizado com sucesso! O modelo `{modelo_antigo}` está agora em produção.")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Erro ao fazer rollback: {e}")
    else:
        st.warning("A pasta `old/` não existe ou está vazia.")
        
    st.divider()
    
    # --- 4. LOG DE AUDITORIA ---
    st.subheader("📋 Log de Auditoria")
    query_log = """
        SELECT p.timestamp, p.action, t.model_name, t.r2 
        FROM model_promotions p
        LEFT JOIN training_runs t ON p.run_id = t.id
        ORDER BY p.timestamp DESC
    """
    df_log = pd.read_sql_query(query_log, conn)
    if not df_log.empty:
        st.dataframe(df_log, hide_index=True, width='stretch')
    else:
        st.info("Nenhuma ação registrada.")
        
    conn.close()