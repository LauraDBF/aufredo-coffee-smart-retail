# src/data_loader.py
import pandas as pd
import streamlit as st
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_data
def load_real_data(source: str = "index_1") -> pd.DataFrame:
    """Carrega uma fonte de vendas sem combinar arquivos automaticamente."""
    arquivos = {
        "index_1": "index_1.csv",
        "index_2": "index_2.csv",
    }
    if source not in arquivos:
        raise ValueError(f"Fonte desconhecida: {source}. Opções: {', '.join(arquivos)}")

    csv_path = os.path.join(BASE_DIR, "data", "raw", arquivos[source])
    
    try:
        df = pd.read_csv(csv_path)
        
        required_columns = {"date", "datetime", "cash_type", "money", "coffee_name"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(f"{source} não contém as colunas obrigatórias: {sorted(missing_columns)}")

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df["money"] = pd.to_numeric(df["money"], errors="coerce")
        if df[["date", "datetime", "cash_type", "money", "coffee_name"]].isna().any().any():
            raise ValueError(f"{source} contém datas, valores ou produtos ausentes/inválidos.")
        if not np.isfinite(df["money"].to_numpy(dtype=float)).all():
            raise ValueError(f"{source} contém valores de venda não finitos.")
        if df["coffee_name"].astype("string").str.strip().eq("").any():
            raise ValueError(f"{source} contém produtos sem identificação.")
        
        if "card" not in df:
            df["card"] = pd.NA

        payment_methods = df["cash_type"].astype("string").str.strip().str.casefold()
        unknown_methods = set(payment_methods.dropna().unique()) - {"card", "cash"}
        if unknown_methods:
            raise ValueError(f"{source} contém meios de pagamento não reconhecidos: {sorted(unknown_methods)}")

        df["payment_method"] = payment_methods.map({"card": "Card", "cash": "Cash"})
        df["source_file"] = arquivos[source]
        
        df["hour"] = df["datetime"].dt.hour
        df["day_of_week"] = df["datetime"].dt.day_name()
        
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