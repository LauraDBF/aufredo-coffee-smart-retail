# app/main.py
import streamlit as st
import sys
import os
import json
import joblib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
st.set_page_config(page_title="Aufredo Coffee Smart Retail", layout="wide")

# Adiciona a Logo
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
logo_path = os.path.join(BASE_DIR, "logo-cafeteria-Aufredo.png")
if os.path.exists(logo_path):
    st.logo(logo_path, size="large")

# --- ESTADO GLOBAL (Carrega o modelo) ---
# Função para carregar o modelo (reutilizada no botão de recarregar)
def load_production_model():
    try:
        from src.model_trainer import PRD_DIR
        prod_model_path = os.path.join(PRD_DIR, "production_model.pkl")
        
        if os.path.exists(prod_model_path):
            st.session_state.model = joblib.load(prod_model_path)
            st.session_state.model_loaded = True
        else:
            st.session_state.model_loaded = False
    except Exception as e:
        st.sidebar.error(f"Erro ao carregar o modelo: {e}")
        st.session_state.model_loaded = False

# Carrega na inicialização
if 'model_loaded' not in st.session_state:
    load_production_model()

# --- NAVEGAÇÃO LATERAL MODERNA ---
with st.sidebar:
    st.markdown("### Navegação")
    
    # Inicializa a página atual no estado da sessão se não existir
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Home"
        
    # Cria os botões na ordem desejada
    if st.button("🏠 Home", width='stretch'): 
        st.session_state.current_page = "Home"
        
    if st.button("🔬 Análise", width='stretch'): 
        st.session_state.current_page = "Análise"
        
    if st.button("🧪 Laboratório", width='stretch'): 
        st.session_state.current_page = "Laboratorio"
        
    if st.button("📈 Previsão", width='stretch'): 
        st.session_state.current_page = "Previsão"
        
    if st.button("📦 Estoque", width='stretch'): 
        st.session_state.current_page = "Estoque"
        
    if st.button("📅 Escala", width='stretch'): 
        st.session_state.current_page = "Escala"
        
    if st.button("🏛️ Observabilidade", width='stretch'): 
        st.session_state.current_page = "Observabilidade"

    if st.button("💰 Tributário", width='stretch'): 
        st.session_state.current_page = "Tributário"

    st.divider()
    
    # --- BOTÃO DE RECARREGAR MODELO ---
    st.markdown("#### ⚙️ Ações do Sistema")
    st.caption("Se você promoveu um novo modelo, clique abaixo para carregá-lo.")
    
    if st.button("🔄 Recarregar Modelo em Produção", type="secondary", width='stretch'):
        load_production_model()
        if st.session_state.model_loaded:
            st.success("Modelo recarregado com sucesso!")
        else:
            st.error("Falha ao carregar o modelo. Verifique a pasta prd/.")

# --- ROTEAMENTO DAS PÁGINAS ---
pagina = st.session_state.current_page

if pagina == "Home":
    from app.components import home
    home.render()

elif pagina == "Análise":
    from app.components import tab_analise
    tab_analise.render()

elif pagina == "Laboratorio":
    from app.components import tab_laboratorio
    tab_laboratorio.render()

elif pagina == "Previsão":
    if st.session_state.model_loaded:
        from app.components import tab_previsao
        tab_previsao.render()
    else:
        st.warning("⚠️ Previsão indisponível: modelo não encontrado ou inválido. Verifique se um modelo foi promovido na aba de Observabilidade.")
        st.info("💡 **Dica:** Se você já promoveu um modelo, clique no botão **'🔄 Recarregar Modelo em Produção'** na barra lateral esquerda.")

elif pagina == "Estoque":
    from app.components import tab_estoque
    tab_estoque.render()

elif pagina == "Escala":
    from app.components import tab_escala
    tab_escala.render()

elif pagina == "Observabilidade":
    from app.components import tab_observabilidade
    tab_observabilidade.render()

elif pagina == "Tributário":
    from app.components import tab_tributario
    tab_tributario.render()