# src/data_loader.py
import pandas as pd
import streamlit as st
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_data
def load_real_data():
    """Carrega os dados reais do CSV index_1.csv."""
    csv_path = os.path.join(BASE_DIR, "data", "raw", "index_1.csv")
    
    try:
        df = pd.read_csv(csv_path)
        
        # Converter colunas de data para datetime
        df['date'] = pd.to_datetime(df['date'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        
        # Tratar a coluna 'card' (nulos = pagamento em dinheiro)
        df['payment_method'] = df['card'].apply(lambda x: 'Card' if pd.notnull(x) else 'Cash')
        
        # Extrair hora e dia da semana
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.day_name()
        
        return df
    except FileNotFoundError:
        st.error(f"Arquivo não encontrado no caminho: {csv_path}")
        return pd.DataFrame()

def prepare_features_for_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma os dados brutos em features numéricas para o XGBoost.
    Remove textos e aplica One-Hot Encoding para evitar erros.
    """
    df_features = df.copy()
    
    # 1. Cria features temporais
    df_features['hour'] = df_features['datetime'].dt.hour
    df_features['day_of_week'] = df_features['datetime'].dt.dayofweek
    df_features['month'] = df_features['datetime'].dt.month
    
    # 2. Transforma textos em números (coffee_name e cash_type)
    df_features = pd.get_dummies(df_features, columns=['coffee_name', 'cash_type'], drop_first=True)
    
    # 3. DESTRÓI tudo o que for texto ou data que o XGBoost não aceita
    colunas_para_dropar = ['date', 'datetime', 'card', 'source_file', 'payment_method']
    df_features = df_features.drop(columns=colunas_para_dropar, errors='ignore')
    
    # 4. Garante que tudo seja número (booleano vira 0/1)
    for col in df_features.columns:
        if df_features[col].dtype == 'bool':
            df_features[col] = df_features[col].astype(int)
            
    return df_features