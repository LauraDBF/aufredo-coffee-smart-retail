import os
import joblib
import json
import pandas as pd
import numpy as np
from datetime import datetime
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from prophet import Prophet
from src.observability_db import init_db, DB_PATH
import sqlite3
import shutil

# Caminhos base do projeto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Definição da estrutura de pastas para governança de modelos
MODELS_DIR = os.path.join(BASE_DIR, "models", "registry")
PRD_DIR = os.path.join(MODELS_DIR, "prd")      # Onde ficam os modelos em produção
OLD_DIR = os.path.join(MODELS_DIR, "old")      # Onde ficam os modelos antigos (histórico)

# Garante que as pastas existam
for pasta in [MODELS_DIR, PRD_DIR, OLD_DIR]:
    if not os.path.exists(pasta):
        os.makedirs(pasta)

def get_hora_brasil():
    """Retorna a data/hora atual formatada. Usa a hora local do sistema."""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def save_model_with_metadata(model, model_name: str, metadata: dict):
    """Salva o modelo e seus metadados (P0.2) na pasta raiz (para experimentos)"""
    version = f"v{metadata.get('version', '1.0.0')}"
    date_str = datetime.now().strftime("%Y-%m-%d")
    filename = f"{model_name}_{version}_{date_str}.pkl"
    
    filepath = os.path.join(MODELS_DIR, filename)
    
    joblib.dump(model, filepath)
    
    metadata['filename'] = filename
    metadata['saved_at'] = date_str
    meta_path = os.path.join(MODELS_DIR, f"{model_name}_{version}.json")
    
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)
        
    print(f"✅ Modelo salvo com sucesso em: {filepath}")

def load_model_safely(model_name: str, expected_features: list):
    """
    Carrega o modelo validando se ele está de acordo com o esperado.
    """
    files = [f for f in os.listdir(MODELS_DIR) if f.startswith(model_name) and f.endswith('.pkl')]
    
    if not files:
        raise FileNotFoundError(f"Nenhum modelo .pkl encontrado na pasta {MODELS_DIR} para '{model_name}'.")
    
    latest_file = sorted(files)[-1]
    filepath = os.path.join(MODELS_DIR, latest_file)
    
    try:
        model = joblib.load(filepath)
    except Exception as e:
        raise RuntimeError(f"Falha ao carregar o modelo {latest_file}. Erro: {e}")
    
    if hasattr(model, 'feature_names_in_'):
        model_features = list(model.feature_names_in_)
        missing = [f for f in expected_features if f not in model_features]
        if missing:
            raise ValueError(f"Schema incompatível. Features faltando no modelo: {missing}")
            
    return model

def backtest_model(df_raw: pd.DataFrame, target_col: str = 'money', test_size: float = 0.2):
    """
    Treina o modelo em uma parte dos dados e prevê no resto.
    Lida com XGBoost (transação) e Prophet (diário) de forma inteligente, 
    buscando sempre o modelo em produção na pasta 'prd'.
    """
    from src.data_loader import prepare_features_for_model
    
    prod_model_path = os.path.join(PRD_DIR, "production_model.pkl")
    is_prophet = False
    
    # 1. Tenta carregar o modelo de produção
    if os.path.exists(prod_model_path):
        try:
            model = joblib.load(prod_model_path)
            if model.__class__.__name__ == 'Prophet':
                is_prophet = True
        except Exception:
            pass

    # 2. Prepara os dados e roda o modelo
    if is_prophet:
        # --- FLUXO PROPHET (DADOS DIÁRIOS) ---
        df_model = df_raw.groupby('date')[target_col].sum().reset_index()
        df_model = df_model.sort_values('date').reset_index(drop=True)
        df_model['ds'] = df_model['date']
        df_model['y'] = df_model[target_col]
        
        split_idx = int(len(df_model) * (1 - test_size))
        train_df = df_model.iloc[:split_idx]
        test_df = df_model.iloc[split_idx:]
        
        if not os.path.exists(prod_model_path):
            model = Prophet(weekly_seasonality=True, yearly_seasonality=False)
            model.fit(train_df[['ds', 'y']])
        
        forecast = model.predict(test_df[['ds']])
        preds = forecast['yhat'].values
        y_test = test_df['y'].values
        datas_test = test_df['ds'].values
        
        df_resultado = pd.DataFrame({'Data': datas_test, 'Real': y_test, 'Previsto': preds}).sort_values('Data')
        
    else:
        # --- FLUXO XGBOOST (TRANSAÇÃO A TRANSAÇÃO) ---
        # Transforma os textos em números ANTES de mandar pro modelo
        df_model = prepare_features_for_model(df_raw)
        
        # Guardamos a data para o eixo X do gráfico
        if 'date' in df_raw.columns:
            datas = df_raw['date']
        elif 'datetime' in df_raw.columns:
            datas = df_raw['datetime']
        else:
            datas = pd.Series(range(len(df_model)))
            
        drop_cols = [target_col, 'date', 'datetime', 'card', 'source_file']
        features = [c for c in df_model.columns if c not in drop_cols]
        
        X = df_model[features]
        y = df_model[target_col]

        X_train, X_test, y_train, y_test, datas_train, datas_test = train_test_split(
            X, y, datas, test_size=test_size, shuffle=False 
        )

        if os.path.exists(prod_model_path):
            model = joblib.load(prod_model_path)
            try:
                preds = model.predict(X_test)
            except Exception:
                # Se o modelo de produção for incompatível, treina um XGBoost na hora
                model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
        else:
            model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        df_resultado = pd.DataFrame({'Data': datas_test, 'Real': y_test, 'Previsto': preds}).sort_values('Data')

    # 3. Calcula Métricas
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    metricas = {'mae': round(mae, 2), 'rmse': round(rmse, 2), 'r2': round(r2, 4)}
    return df_resultado, metricas

def train_and_compare_models(df_raw: pd.DataFrame, target_col: str = 'money', models_config: dict = None):
    init_db()
    
    # 1. AGREGA OS DADOS POR DIA
    df_daily = df_raw.groupby('date')[target_col].sum().reset_index()
    df_daily = df_daily.sort_values('date').reset_index(drop=True)
    
    # Cria features numéricas
    df_daily['day_of_week'] = df_daily['date'].dt.dayofweek
    df_daily['month'] = df_daily['date'].dt.month
    df_daily['day'] = df_daily['date'].dt.day
    
    # Para o Prophet
    df_daily['ds'] = df_daily['date']
    df_daily['y'] = df_daily[target_col]
    
    # Separação Treino/Teste
    split_idx = int(len(df_daily) * 0.8)
    train_df = df_daily.iloc[:split_idx]
    test_df = df_daily.iloc[split_idx:]
    
    features = ['day_of_week', 'month', 'day']
    X_train, y_train = train_df[features], train_df['y']
    X_test, y_test = test_df[features], test_df['y']
    
    results = {}
    trained_models = {}
    
    for model_name, config in models_config.items():
        try:
            if model_name == 'Prophet':
                model = Prophet(**config)
                model.fit(train_df[['ds', 'y']])
                forecast = model.predict(test_df[['ds']])
                preds = forecast['yhat'].values
            else:
                if model_name == 'XGBoost':
                    model = xgb.XGBRegressor(**config)
                elif model_name == 'Gradient Boosting':
                    model = GradientBoostingRegressor(**config)
                elif model_name == 'Random Forest':
                    model = RandomForestRegressor(**config)
                elif model_name == 'Regressão Linear':
                    model = LinearRegression(**config)
                else:
                    continue
                    
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
            
            mae = mean_absolute_error(y_test, preds)
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            r2 = r2_score(y_test, preds)
            
            # Calcula Métricas
            metricas = calcular_metricas_completas(y_test, preds)
            results[model_name] = metricas
            trained_models[model_name] = model
            
            # >>> INSERE O HORÁRIO LOCAL (DO SISTEMA) NO BANCO <<<
            agora_br = get_hora_brasil()
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO training_runs (timestamp, model_name, params, mae, rmse, r2, mlflow_run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (agora_br, model_name, json.dumps(config), results[model_name]['MAE'], results[model_name]['RMSE'], results[model_name]['R²'], "run_id_mlflow_aqui"))
            conn.commit()
            conn.close()
            
        except Exception as e:
            results[model_name] = {'Erro': str(e)}
            
    return results, trained_models

def promote_model_to_production(model, model_name: str, run_id: int, metrics: dict):
    """
    Salva o modelo escolhido como o modelo de produção na pasta 'prd' e 
    move o antigo para a pasta 'old'.
    """
    prod_filepath = os.path.join(PRD_DIR, "production_model.pkl")
    meta_path = os.path.join(PRD_DIR, "production_metadata.json")
    
    # Se já existe um modelo, move para a pasta OLD antes de sobrescrever
    if os.path.exists(prod_filepath):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        old_model_path = os.path.join(OLD_DIR, f"production_model_{timestamp}.pkl")
        shutil.move(prod_filepath, old_model_path)

    # Salva o novo modelo
    joblib.dump(model, prod_filepath)
    
    # Salva metadados
    metadata = {
        "model_name": model_name,
        "run_id": run_id,
        "metrics": metrics,
        "promoted_at": get_hora_brasil()
    }
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)
    
    # >>> INSERE O HORÁRIO LOCAL (DO SISTEMA) NO LOG DE AUDITORIA <<<
    agora_br = get_hora_brasil()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("UPDATE training_runs SET status = 'archived' WHERE status = 'production'")
    cursor.execute("UPDATE training_runs SET status = 'production' WHERE id = ?", (run_id,))
    cursor.execute("INSERT INTO model_promotions (timestamp, run_id, action) VALUES (?, ?, 'promote')", (agora_br, run_id))
    conn.commit()
    conn.close()
    
    return True

def predict_stock(demand_forecast: float, lead_time_days: int, safety_stock: float) -> dict:
    """P1.8 e P1.9 - Cálculo de ponto de pedido e estoque de segurança"""
    reorder_point = (demand_forecast * lead_time_days) + safety_stock
    
    return {
        "reorder_point": reorder_point,
        "demand_forecast": demand_forecast,
        "safety_stock": safety_stock,
        "alert": demand_forecast < reorder_point
    }

def calcular_metricas_completas(y_true, y_pred):
    """Calcula um conjunto abrangente de métricas de regressão."""
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (evita divisão por zero adicionando um epsilon)
    epsilon = 1e-10
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    
    # Erro Médio (Viés)
    erro_medio = np.mean(y_pred - y_true)
    
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R²": round(r2, 4),
        "MAPE (%)": round(mape, 2),
        "Viés (R$)": round(erro_medio, 2)
    }