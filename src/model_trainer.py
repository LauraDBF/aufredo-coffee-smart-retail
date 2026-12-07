# src/model_trainer.py
import os
import joblib
import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
from src.observability_db import init_db, DB_PATH
import sqlite3
import shutil
from src.model_registry import MODELOS_DISPONIVEIS
import time
import holidays
from prophet import Prophet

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

# --- BILL OF MATERIALS (BOM) - Receita dos Cafés ---
BOM_CAFES = {
    'Americano': {'cafe': 14, 'leite': 0, 'acucar': 5, 'copo': 1, 'tampa': 1},
    'Americano with Milk': {'cafe': 14, 'leite': 100, 'acucar': 5, 'copo': 1, 'tampa': 1},
    'Cappuccino': {'cafe': 7, 'leite': 150, 'acucar': 10, 'copo': 1, 'tampa': 1},
    'Latte': {'cafe': 7, 'leite': 200, 'acucar': 5, 'copo': 1, 'tampa': 1},
    'Cortado': {'cafe': 7, 'leite': 50, 'acucar': 5, 'copo': 1, 'tampa': 1},
    'Espresso': {'cafe': 7, 'leite': 0, 'acucar': 0, 'copo': 1, 'tampa': 1},
}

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
    """Carrega o modelo validando se ele está de acordo com o esperado."""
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

def calcular_metricas_completas(y_true, y_pred):
    """Calcula um espectro abrangente de métricas de regressão e classificação (direção)."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    epsilon = 1e-10
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    vies = np.mean(y_pred - y_true)
    
    if len(y_true) > 1:
        y_true_dir = (np.diff(y_true) > 0).astype(int)
        y_pred_dir = (np.diff(y_pred) > 0).astype(int)
        
        acuracia = accuracy_score(y_true_dir, y_pred_dir)
        precisao = precision_score(y_true_dir, y_pred_dir, zero_division=0)
        recall = recall_score(y_true_dir, y_pred_dir, zero_division=0)
        f1 = f1_score(y_true_dir, y_pred_dir, zero_division=0)
    else:
        acuracia = precisao = recall = f1 = 0.0
        
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R²": round(r2, 4),
        "MAPE (%)": round(mape, 2),
        "Viés (R$)": round(vies, 2),
        "Acurácia (Direção)": round(acuracia * 100, 2),
        "Precisão (Dir.)": round(precisao * 100, 2),
        "Recall (Dir.)": round(recall * 100, 2),
        "F1-Score (Dir.)": round(f1 * 100, 2)
    }

def train_and_compare_models_daily(df_raw: pd.DataFrame, target_col: str = 'money', models_config: dict = None):
    """Treina modelos com granularidade DIÁRIA."""
    init_db()
    
    df_daily = df_raw.groupby('date')[target_col].sum().reset_index()
    df_daily = df_daily.sort_values('date').reset_index(drop=True)
    
    df_daily['day_of_week'] = df_daily['date'].dt.dayofweek
    df_daily['month'] = df_daily['date'].dt.month
    df_daily['day'] = df_daily['date'].dt.day
    df_daily['is_weekend'] = df_daily['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df_daily['is_payday'] = df_daily['date'].dt.day.apply(lambda x: 1 if x in [5, 20] else 0)
    
    br_holidays = holidays.Brazil()
    df_daily['is_holiday'] = df_daily['date'].dt.date.apply(lambda x: 1 if x in br_holidays else 0)
    
    df_daily['lag_1'] = df_daily[target_col].shift(1)
    df_daily['lag_7'] = df_daily[target_col].shift(7)
    df_daily['rolling_mean_7'] = df_daily[target_col].shift(1).rolling(window=7).mean()
    
    df_daily = df_daily.dropna().reset_index(drop=True)
    df_daily['ds'] = df_daily['date']
    df_daily['y'] = df_daily[target_col]

    splits = [0.6, 0.7, 0.8]
    features = ['day_of_week', 'month', 'day', 'is_weekend', 'lag_1', 'lag_7', 'rolling_mean_7', 'is_payday', 'is_holiday']
    
    results, trained_models = {}, {}
    
    split_idx_final = int(len(df_daily) * 0.8)
    df_base_grafico = df_daily.iloc[split_idx_final:].copy()
    dados_teste_grafico_final = pd.DataFrame({'Data': df_base_grafico['date'], 'Real': df_base_grafico['y']})
    
    for model_name, params in models_config.items():
        metricas_splits, tempo_total = [], 0
        try:
            if model_name not in MODELOS_DISPONIVEIS:
                raise ValueError(f"Modelo {model_name} não encontrado no registro.")
                
            wrapper = MODELOS_DISPONIVEIS[model_name]['wrapper']
            preds_ultimo_split = None 

            for split_ratio in splits:
                split_idx = int(len(df_daily) * split_ratio)
                train_df = df_daily.iloc[:split_idx]
                test_df = df_daily.iloc[split_idx:]
                
                X_train, y_train = train_df[['date'] + features], train_df['y']
                X_test, y_test = test_df[['date'] + features], test_df['y']
                
                start_time = time.time()
                
                if model_name == 'Prophet':
                    # O Prophet exige o formato ds, y. 
                    # Passamos o X_train com a data e o y_train
                    train_prophet = pd.DataFrame({
                        'ds': pd.to_datetime(X_train['date']),
                        'y': y_train.values
                    })
                    test_prophet = pd.DataFrame({
                        'ds': pd.to_datetime(X_test['date'])
                    })
                    
                    wrapper.train(train_prophet, y_train, params)
                    preds = wrapper.predict(test_prophet)
                else:
                    X_train_num = X_train.drop(columns=['date'], errors='ignore')
                    X_test_num = X_test.drop(columns=['date'], errors='ignore')
                    wrapper.train(X_train_num, y_train, params)
                    preds = wrapper.predict(X_test_num)
                
                tempo_total += time.time() - start_time
                
                if split_ratio == 0.8:
                    preds_ultimo_split = preds
                
                metricas_splits.append(calcular_metricas_completas(y_test, preds))
            
            df_metricas = pd.DataFrame(metricas_splits)
            results[model_name] = {
                "MAE": round(df_metricas['MAE'].mean(), 2),
                "RMSE": round(df_metricas['RMSE'].mean(), 2),
                "R²": round(df_metricas['R²'].mean(), 4),
                "Desvio R²": round(df_metricas['R²'].std(), 4),
                "MAPE (%)": round(df_metricas['MAPE (%)'].mean(), 2),
                "Viés (R$)": round(df_metricas['Viés (R$)'].mean(), 2),
                "Acurácia (Direção)": round(df_metricas['Acurácia (Direção)'].mean(), 2),
                "F1-Score (Dir.)": round(df_metricas['F1-Score (Dir.)'].mean(), 2),
                "Tempo (s)": round(tempo_total, 2)
            }
            trained_models[model_name] = wrapper.model
            
            if preds_ultimo_split is not None:
                dados_teste_grafico_final['Previsto_' + model_name] = preds_ultimo_split
            
            agora_br = get_hora_brasil()
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO training_runs (timestamp, model_name, granularity, params, mae, rmse, r2, training_time_seconds, mlflow_run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (agora_br, model_name, 'daily', json.dumps(params), results[model_name]['MAE'], results[model_name]['RMSE'], results[model_name]['R²'], results[model_name]['Tempo (s)'], "run_id_mlflow_aqui"))
            conn.commit()
            conn.close()
            
        except Exception as e:
            results[model_name] = {'Erro': str(e)}
            
    return results, trained_models, dados_teste_grafico_final

def train_and_compare_models_hourly(df_raw: pd.DataFrame, target_col: str = 'money', models_config: dict = None):
    """Treina modelos com granularidade HORÁRIA."""
    init_db()
    
    df_raw['datetime_hour'] = df_raw['datetime'].dt.floor('h')
    df_hourly = df_raw.groupby('datetime_hour')[target_col].sum().reset_index()
    df_hourly = df_hourly.sort_values('datetime_hour').reset_index(drop=True)
    
    df_hourly['date'] = df_hourly['datetime_hour'].dt.date
    df_hourly['hour'] = df_hourly['datetime_hour'].dt.hour
    df_hourly['day_of_week'] = df_hourly['datetime_hour'].dt.dayofweek
    df_hourly['month'] = df_hourly['datetime_hour'].dt.month
    df_hourly['day'] = df_hourly['datetime_hour'].dt.day
    df_hourly['is_weekend'] = df_hourly['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df_hourly['is_payday'] = df_hourly['day'].apply(lambda x: 1 if x in [5, 20] else 0)
    
    from src.weather_utils import merge_weather
    df_hourly['datetime'] = df_hourly['datetime_hour']
    df_hourly = merge_weather(df_hourly)
    df_hourly['is_chuva'] = df_hourly['is_chuva'].fillna(0).astype(int)
    df_hourly['temperature_2m'] = df_hourly['temperature_2m'].fillna(20.0)
    
    df_hourly['lag_1h'] = df_hourly[target_col].shift(1)
    df_hourly['lag_24h'] = df_hourly[target_col].shift(24)
    df_hourly['rolling_mean_3h'] = df_hourly[target_col].shift(1).rolling(window=3).mean()
    df_hourly = df_hourly.dropna().reset_index(drop=True)
    
    df_hourly['ds'] = df_hourly['datetime_hour']
    df_hourly['y'] = df_hourly[target_col]

    splits = [0.6, 0.7, 0.8]
    features = ['hour', 'day_of_week', 'month', 'day', 'is_weekend', 'is_payday', 'is_chuva', 'temperature_2m', 'lag_1h', 'lag_24h', 'rolling_mean_3h']
    
    results, trained_models = {}, {}
    split_idx_final = int(len(df_hourly) * 0.8)
    df_base_grafico = df_hourly.iloc[split_idx_final:].copy()
    dados_teste_grafico_final = pd.DataFrame({'Data': df_base_grafico['datetime_hour'], 'Real': df_base_grafico['y']})
    
    for model_name, params in models_config.items():
        metricas_splits, tempo_total = [], 0
        try:
            if model_name not in MODELOS_DISPONIVEIS:
                raise ValueError(f"Modelo {model_name} não encontrado no registro.")
                
            wrapper = MODELOS_DISPONIVEIS[model_name]['wrapper']
            preds_ultimo_split = None 

            for split_ratio in splits:
                split_idx = int(len(df_hourly) * split_ratio)
                train_df = df_hourly.iloc[:split_idx]
                test_df = df_hourly.iloc[split_idx:]
                
                X_train, y_train = train_df[features], train_df['y']
                X_test, y_test = test_df[features], test_df['y']
                
                start_time = time.time()
                
                if model_name == 'Prophet':
                    wrapper.train(X_train, y_train, params)
                    preds = wrapper.predict(X_test)
                else:
                    wrapper.train(X_train, y_train, params)
                    preds = wrapper.predict(X_test)
                
                tempo_total += time.time() - start_time
                
                if split_ratio == 0.8:
                    preds_ultimo_split = preds
                
                metricas_splits.append(calcular_metricas_completas(y_test, preds))
            
            df_metricas = pd.DataFrame(metricas_splits)
            results[model_name] = {
                "MAE": round(df_metricas['MAE'].mean(), 2),
                "RMSE": round(df_metricas['RMSE'].mean(), 2),
                "R²": round(df_metricas['R²'].mean(), 4),
                "Desvio R²": round(df_metricas['R²'].std(), 4),
                "MAPE (%)": round(df_metricas['MAPE (%)'].mean(), 2),
                "Viés (R$)": round(df_metricas['Viés (R$)'].mean(), 2),
                "Acurácia (Direção)": round(df_metricas['Acurácia (Direção)'].mean(), 2),
                "F1-Score (Dir.)": round(df_metricas['F1-Score (Dir.)'].mean(), 2),
                "Tempo (s)": round(tempo_total, 2)
            }
            trained_models[model_name] = wrapper.model
            
            if preds_ultimo_split is not None:
                dados_teste_grafico_final['Previsto_' + model_name] = preds_ultimo_split
            
            agora_br = get_hora_brasil()
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO training_runs (timestamp, model_name, granularity, params, mae, rmse, r2, training_time_seconds, mlflow_run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (agora_br, model_name, 'hourly', json.dumps(params), results[model_name]['MAE'], results[model_name]['RMSE'], results[model_name]['R²'], results[model_name]['Tempo (s)'], "run_id_mlflow_aqui"))
            conn.commit()
            conn.close()
            
        except Exception as e:
            results[model_name] = {'Erro': str(e)}
            
    return results, trained_models, dados_teste_grafico_final

def backtest_model(df_raw: pd.DataFrame, target_col: str = 'money', test_size: float = 0.2, granularity: str = 'daily'):
    """Treina o modelo de PRODUÇÃO em uma parte dos dados e prevê no resto."""
    from src.data_loader import prepare_features_for_model
    
    prod_model_path = os.path.join(PRD_DIR, "production_model.pkl")
    is_prophet = False
    
    if os.path.exists(prod_model_path):
        try:
            model = joblib.load(prod_model_path)
            if model.__class__.__name__ == 'Prophet':
                is_prophet = True
        except Exception:
            pass

    if granularity == 'daily':
        df_daily = df_raw.groupby('date')[target_col].sum().reset_index()
        df_daily = df_daily.sort_values('date').reset_index(drop=True)
        
        df_daily['day_of_week'] = df_daily['date'].dt.dayofweek
        df_daily['month'] = df_daily['date'].dt.month
        df_daily['day'] = df_daily['date'].dt.day
        df_daily['is_weekend'] = df_daily['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
        df_daily['is_payday'] = df_daily['date'].dt.day.apply(lambda x: 1 if x in [5, 20] else 0)
        br_holidays = holidays.Brazil()
        df_daily['is_holiday'] = df_daily['date'].dt.date.apply(lambda x: 1 if x in br_holidays else 0)
        df_daily['lag_1'] = df_daily[target_col].shift(1)
        df_daily['lag_7'] = df_daily[target_col].shift(7)
        df_daily['rolling_mean_7'] = df_daily[target_col].shift(1).rolling(window=7).mean()
        df_daily = df_daily.dropna().reset_index(drop=True)
        
        split_idx = int(len(df_daily) * (1 - test_size))
        test_df = df_daily.iloc[split_idx:]
        
        features = ['day_of_week', 'month', 'day', 'is_weekend', 'lag_1', 'lag_7', 'rolling_mean_7', 'is_payday', 'is_holiday']
        X_test = test_df[features]
        y_test = test_df[target_col]
        datas_test = test_df['date'].values
        
        if os.path.exists(prod_model_path):
            model = joblib.load(prod_model_path)
            if hasattr(model, 'feature_names_in_'):
                features_modelo = [f for f in model.feature_names_in_ if f in features]
            else:
                features_modelo = features
            preds = model.predict(X_test[features_modelo])
        else:
            import xgboost as xgb
            model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
            model.fit(X_test, y_test)
            preds = model.predict(X_test)

        df_resultado = pd.DataFrame({'Data': datas_test, 'Real': y_test, 'Previsto': preds}).sort_values('Data')
    
    else: # Hourly
        df_raw['datetime_hour'] = df_raw['datetime'].dt.floor('h')
        df_hourly = df_raw.groupby('datetime_hour')[target_col].sum().reset_index()
        df_hourly = df_hourly.sort_values('datetime_hour').reset_index(drop=True)
        
        df_hourly['date'] = df_hourly['datetime_hour'].dt.date
        df_hourly['hour'] = df_hourly['datetime_hour'].dt.hour
        df_hourly['day_of_week'] = df_hourly['datetime_hour'].dt.dayofweek
        df_hourly['month'] = df_hourly['datetime_hour'].dt.month
        df_hourly['day'] = df_hourly['datetime_hour'].dt.day
        df_hourly['is_weekend'] = df_hourly['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
        df_hourly['is_payday'] = df_hourly['day'].apply(lambda x: 1 if x in [5, 20] else 0)
        
        from src.weather_utils import merge_weather
        df_hourly['datetime'] = df_hourly['datetime_hour']
        df_hourly = merge_weather(df_hourly)
        df_hourly['is_chuva'] = df_hourly['is_chuva'].fillna(0).astype(int)
        df_hourly['temperature_2m'] = df_hourly['temperature_2m'].fillna(20.0)
        
        df_hourly['lag_1h'] = df_hourly[target_col].shift(1)
        df_hourly['lag_24h'] = df_hourly[target_col].shift(24)
        df_hourly['rolling_mean_3h'] = df_hourly[target_col].shift(1).rolling(window=3).mean()
        df_hourly = df_hourly.dropna().reset_index(drop=True)
        
        split_idx = int(len(df_hourly) * (1 - test_size))
        test_df = df_hourly.iloc[split_idx:]
        
        features = ['hour', 'day_of_week', 'month', 'day', 'is_weekend', 'is_payday', 'is_chuva', 'temperature_2m', 'lag_1h', 'lag_24h', 'rolling_mean_3h']
        X_test = test_df[features]
        y_test = test_df[target_col]
        datas_test = test_df['datetime_hour'].values
        
        if os.path.exists(prod_model_path):
            model = joblib.load(prod_model_path)
            if hasattr(model, 'feature_names_in_'):
                features_modelo = [f for f in model.feature_names_in_ if f in features]
            else:
                features_modelo = features
            preds = model.predict(X_test[features_modelo])
        else:
            import xgboost as xgb
            model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
            model.fit(X_test, y_test)
            preds = model.predict(X_test)

        df_resultado = pd.DataFrame({'Data': datas_test, 'Real': y_test, 'Previsto': preds}).sort_values('Data')

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    metricas = {'mae': round(mae, 2), 'rmse': round(rmse, 2), 'r2': round(r2, 4)}
    return df_resultado, metricas

def promote_model_to_production(model, model_name: str, run_id: int, metrics: dict):
    """Salva o modelo escolhido como o modelo de produção e atualiza o banco."""
    prod_filepath = os.path.join(PRD_DIR, "production_model.pkl")
    meta_path = os.path.join(PRD_DIR, "production_metadata.json")
    
    if os.path.exists(prod_filepath):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        old_model_path = os.path.join(OLD_DIR, f"production_model_{timestamp}.pkl")
        shutil.move(prod_filepath, old_model_path)

    joblib.dump(model, prod_filepath)
    
    metadata = {
        "model_name": model_name,
        "run_id": run_id,
        "metrics": metrics,
        "promoted_at": get_hora_brasil()
    }
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)
    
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
    reorder_point = (demand_forecast * lead_time_days) + safety_stock
    return {"reorder_point": reorder_point, "demand_forecast": demand_forecast, "safety_stock": safety_stock, "alert": demand_forecast < reorder_point}

def calcular_necessidade_estoque(df_previsao_vendas: pd.DataFrame) -> pd.DataFrame:
    necessidades = {'cafe_g': 0, 'leite_ml': 0, 'acucar_g': 0, 'copos': 0, 'tampas': 0}
    for _, row in df_previsao_vendas.iterrows():
        cafe, qtd = row['coffee_name'], row['quantidade']
        if cafe in BOM_CAFES:
            ing = BOM_CAFES[cafe]
            necessidades['cafe_g'] += ing['cafe'] * qtd
            necessidades['leite_ml'] += ing['leite'] * qtd
            necessidades['acucar_g'] += ing['acucar'] * qtd
            necessidades['copos'] += ing['copo'] * qtd
            necessidades['tampas'] += ing['tampa'] * qtd
    return pd.DataFrame([{
        'Café (kg)': round(necessidades['cafe_g'] / 1000, 2),
        'Leite (L)': round(necessidades['leite_ml'] / 1000, 2),
        'Açúcar (kg)': round(necessidades['acucar_g'] / 1000, 2),
        'Copos': necessidades['copos'],
        'Tampas': necessidades['tampas']
    }])