# src/model_trainer.py
import os
import joblib
import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.observability_db import init_db, DB_PATH
import sqlite3
import pickle
import shutil
import copy
import uuid
from src.model_registry import MODELOS_DISPONIVEIS
import time
from src.forecasting import (
    DAILY_FEATURES,
    build_daily_training_data,
    apply_residual_interval,
    empirical_residual_interval,
    expanding_window_splits,
    recursive_daily_predictions,
    regression_metrics,
    FEATURE_VERSION,
)

# Caminhos base do projeto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Definição da estrutura de pastas para governança de modelos
MODELS_DIR = os.path.join(BASE_DIR, "models", "registry")
PRD_DIR = os.path.join(MODELS_DIR, "prd")      # Onde ficam os modelos em produção
OLD_DIR = os.path.join(MODELS_DIR, "old")      # Onde ficam os modelos antigos (histórico)
CANDIDATE_DIR = os.path.join(MODELS_DIR, "candidates")

# Garante que as pastas existam
for pasta in [MODELS_DIR, PRD_DIR, OLD_DIR, CANDIDATE_DIR]:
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
    """Calcula métricas de regressão e direção para comparação."""
    metricas = regression_metrics(y_true, y_pred)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    if len(y_true) > 1:
        y_true_dir = (np.diff(y_true) > 0).astype(int)
        y_pred_dir = (np.diff(y_pred) > 0).astype(int)
        
        acuracia = accuracy_score(y_true_dir, y_pred_dir)
        precisao = precision_score(y_true_dir, y_pred_dir, zero_division=0)
        recall = recall_score(y_true_dir, y_pred_dir, zero_division=0)
        f1 = f1_score(y_true_dir, y_pred_dir, zero_division=0)
    else:
        acuracia = precisao = recall = f1 = 0.0
        
    metricas.update({
        "Acurácia (Direção)": round(acuracia * 100, 2),
        "Precisão (Dir.)": round(precisao * 100, 2),
        "Recall (Dir.)": round(recall * 100, 2),
        "F1-Score (Dir.)": round(f1 * 100, 2),
    })
    return metricas

def train_and_compare_models_daily(df_raw: pd.DataFrame, target_col: str = 'money', models_config: dict = None):
    """Treina modelos com granularidade DIÁRIA."""
    init_db()
    if not models_config:
        raise ValueError("Selecione ao menos um modelo para treinamento.")

    df_daily = build_daily_training_data(df_raw, target_col)
    if len(df_daily) < 150:
        raise ValueError(
            "Histórico insuficiente para três validações temporais de 30 observações, "
            "uma janela inicial de 30 e um holdout final de 30; são necessárias ao menos "
            "150 observações diárias válidas."
        )

    splits = expanding_window_splits(len(df_daily), horizon=30, n_splits=3)
    holdout_start = len(df_daily) - 30
    df_train_final = df_daily.iloc[:holdout_start]
    if len(df_train_final) < 10:
        raise ValueError("Histórico insuficiente para reservar o holdout final de 30 observações.")

    raw_daily = df_raw[["date", target_col]].copy()
    raw_daily["date"] = pd.to_datetime(raw_daily["date"], errors="coerce").dt.normalize()
    raw_daily[target_col] = pd.to_numeric(raw_daily[target_col], errors="coerce")
    raw_daily = raw_daily.groupby("date")[target_col].sum().sort_index()
    history_full = raw_daily.reindex(pd.date_range(raw_daily.index.min(), raw_daily.index.max(), freq="D"))
    history_full.index.name = "date"

    results, trained_models, cv_intervals = {}, {}, {}
    last_fold_predictions_by_model = {}
    
    for model_name, params in models_config.items():
        metricas_splits, residuals_by_fold, tempo_total = [], [], 0.0
        try:
            if model_name not in MODELOS_DISPONIVEIS:
                raise ValueError(f"Modelo {model_name} não encontrado no registro.")
                
            is_prophet = model_name == "Prophet"
            for fold_index, (train_end, validation_end) in enumerate(splits):
                train_df = df_daily.iloc[:train_end]
                test_df = df_daily.iloc[train_end:validation_end]
                wrapper = copy.deepcopy(MODELOS_DISPONIVEIS[model_name]["wrapper"])
                start_time = time.time()

                if is_prophet:
                    train_prophet = pd.DataFrame({"ds": train_df["date"], "y": train_df["y"]})
                    wrapper.train(train_prophet, train_df["y"], dict(params))
                else:
                    wrapper.train(train_df[DAILY_FEATURES], train_df["y"], dict(params))

                last_train_date = pd.Timestamp(train_df["date"].max()).normalize()
                future_dates = pd.date_range(last_train_date + pd.Timedelta(days=1), test_df["date"].max(), freq="D")
                fold_history = history_full.loc[:last_train_date]
                predictions = recursive_daily_predictions(
                    wrapper.model, fold_history, future_dates, prophet=is_prophet
                )
                tempo_total += time.time() - start_time

                prediction_by_date = pd.Series(predictions, index=future_dates)
                test_predictions = prediction_by_date.reindex(pd.DatetimeIndex(test_df["date"])).to_numpy()
                if np.isnan(test_predictions).any():
                    raise ValueError("A validação temporal não produziu previsão para todas as datas avaliadas.")
                metricas_splits.append(calcular_metricas_completas(test_df["y"], test_predictions))
                residuals_by_fold.append(test_df["y"].to_numpy() - test_predictions)
                if fold_index == len(splits) - 1:
                    last_fold_predictions_by_model[model_name] = {
                        "dates": pd.DatetimeIndex(test_df["date"]),
                        "actual": test_df["y"].to_numpy(),
                        "predicted": test_predictions,
                    }

            final_wrapper = copy.deepcopy(MODELOS_DISPONIVEIS[model_name]["wrapper"])
            if is_prophet:
                final_wrapper.train(
                    pd.DataFrame({"ds": df_train_final["date"], "y": df_train_final["y"]}),
                    df_train_final["y"],
                    dict(params),
                )
            else:
                final_wrapper.train(df_train_final[DAILY_FEATURES], df_train_final["y"], dict(params))

            df_metricas = pd.DataFrame(metricas_splits)
            results[model_name] = {
                **{
                    metric: round(float(df_metricas[metric].mean()), 4)
                    for metric in df_metricas.columns
                    if metric == "R²"
                },
                **{
                    metric: round(float(df_metricas[metric].mean()), 2)
                    for metric in df_metricas.columns
                    if metric != "R²"
                },
                "Desvio R²": round(float(df_metricas["R²"].std()), 4),
                "Desvio WAPE (%)": round(float(df_metricas["WAPE (%)"].std()), 2),
                "Tempo (s)": round(tempo_total, 2),
            }
            cv_intervals[model_name] = empirical_residual_interval(
                np.concatenate(residuals_by_fold)
            )
            trained_models[model_name] = final_wrapper.model
            
        except (ValueError, TypeError, RuntimeError, ImportError, OverflowError) as e:
            results[model_name] = {'Erro': str(e)}

    if not last_fold_predictions_by_model:
        failures = "; ".join(
            f"{model_name}: {metrics['Erro']}"
            for model_name, metrics in results.items()
            if "Erro" in metrics
        )
        raise RuntimeError(
            "Nenhum modelo foi treinado com sucesso."
            + (f" Falhas: {failures}" if failures else "")
        )

    plot_dates = next(iter(last_fold_predictions_by_model.values()))["dates"]
    plot_data = {"Data": plot_dates}
    for model_name, predictions in last_fold_predictions_by_model.items():
        if model_name not in trained_models:
            continue
        plot_data["Real"] = predictions["actual"]
        plot_data[f"Previsto_{model_name}"] = predictions["predicted"]
    dados_teste_grafico_final = pd.DataFrame(plot_data)
    source_file = (
        str(df_raw["source_file"].dropna().iloc[0])
        if "source_file" in df_raw and df_raw["source_file"].notna().any()
        else "index_1.csv"
    )
    source_name = os.path.splitext(os.path.basename(source_file))[0]
    for model_name, metrics in results.items():
        if "Erro" in metrics or model_name not in trained_models:
            continue
        candidate_path = os.path.join(
            CANDIDATE_DIR, f"candidate_{uuid.uuid4().hex}.pkl"
        )
        joblib.dump(trained_models[model_name], candidate_path)
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """
                    INSERT INTO training_runs
                    (timestamp, model_name, granularity, params, mae, rmse, r2, wape,
                     train_through_date, holdout_end_date,
                     training_time_seconds, mlflow_run_id, source, feature_version, model_path,
                     cv_residual_q10, cv_residual_q90, cv_residual_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        get_hora_brasil(),
                        model_name,
                        "daily",
                        json.dumps(models_config[model_name]),
                        metrics["MAE"],
                        metrics["RMSE"],
                        metrics["R²"],
                        metrics["WAPE (%)"],
                        pd.Timestamp(df_train_final["date"].max()).date().isoformat(),
                        pd.Timestamp(df_daily.iloc[-1]["date"]).date().isoformat(),
                        metrics["Tempo (s)"],
                        None,
                        source_name,
                        FEATURE_VERSION,
                        candidate_path,
                        cv_intervals[model_name]["lower_error"],
                        cv_intervals[model_name]["upper_error"],
                        cv_intervals[model_name]["samples"],
                    ),
                )
        except Exception:
            if os.path.exists(candidate_path):
                os.remove(candidate_path)
            raise

    return results, trained_models, dados_teste_grafico_final

def train_and_compare_models_hourly(df_raw: pd.DataFrame, target_col: str = 'money', models_config: dict = None):
    raise ValueError(
        "Treinamento horário desativado: os arquivos não informam o calendário de funcionamento. "
        "Sem essa informação não é possível distinguir horas fechadas de horas com zero vendas."
    )

def backtest_model(df_raw: pd.DataFrame, target_col: str = 'money', granularity: str = 'daily'):
    """Avalia recursivamente o modelo promovido no holdout reservado."""
    if granularity != "daily":
        raise ValueError("Backtesting horário requer um calendário operacional validado.")

    prod_model_path = os.path.join(PRD_DIR, "production_model.pkl")
    if not os.path.exists(prod_model_path):
        raise FileNotFoundError("Nenhum modelo diário foi promovido para produção.")
    metadata_path = os.path.join(PRD_DIR, "production_metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError("Metadados do modelo em produção ausentes.")
    try:
        model = joblib.load(prod_model_path)
    except (OSError, EOFError, ImportError, ValueError, AttributeError, pickle.UnpicklingError) as exc:
        raise RuntimeError("O artefato de produção está inválido ou incompatível.") from exc
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("granularity") != "daily":
        raise ValueError("O modelo em produção não possui granularidade diária.")
    if metadata.get("feature_version") != FEATURE_VERSION:
        raise ValueError("O modelo em produção usa um schema de features antigo.")
    actual_source = (
        os.path.splitext(os.path.basename(str(df_raw["source_file"].dropna().iloc[0])))[0]
        if "source_file" in df_raw and df_raw["source_file"].notna().any()
        else "index_1"
    )
    if metadata.get("source") != actual_source:
        raise ValueError("A fonte de dados do backtest difere da fonte usada no treinamento.")

    df_daily = build_daily_training_data(df_raw, target_col)
    training_end = metadata.get("train_through_date")
    if not training_end:
        raise ValueError("Metadados não informam a data de corte do treinamento.")
    last_train_date = pd.Timestamp(training_end).normalize()
    train_df = df_daily[df_daily["date"] <= last_train_date]
    holdout_end = metadata.get("holdout_end_date")
    if not holdout_end:
        raise ValueError("Metadados não informam o fim do holdout reservado.")
    holdout_end_date = pd.Timestamp(holdout_end).normalize()
    test_df = df_daily[
        (df_daily["date"] > last_train_date)
        & (df_daily["date"] <= holdout_end_date)
    ]
    if train_df.empty or test_df.empty:
        raise ValueError("Não há observações suficientes antes e depois do corte registrado.")

    raw_daily = df_raw[["date", target_col]].copy()
    raw_daily["date"] = pd.to_datetime(raw_daily["date"], errors="coerce").dt.normalize()
    raw_daily[target_col] = pd.to_numeric(raw_daily[target_col], errors="coerce")
    raw_daily = raw_daily.groupby("date")[target_col].sum().sort_index()
    history = raw_daily.reindex(
        pd.date_range(raw_daily.index.min(), last_train_date, freq="D")
    )
    future_dates = pd.date_range(
        last_train_date + pd.Timedelta(days=1), test_df["date"].max(), freq="D"
    )
    predictions = recursive_daily_predictions(
        model, history, future_dates, prophet=model.__class__.__name__ == "Prophet"
    )
    prediction_by_date = pd.Series(predictions, index=future_dates)
    test_predictions = prediction_by_date.reindex(pd.DatetimeIndex(test_df["date"])).to_numpy()
    if np.isnan(test_predictions).any():
        raise ValueError("O backtest não produziu previsão para todas as datas do holdout.")

    result = pd.DataFrame({
        "Data": pd.DatetimeIndex(test_df["date"]),
        "Real": test_df["y"].to_numpy(),
        "Previsto": test_predictions,
    })
    metrics = regression_metrics(result["Real"], result["Previsto"])
    result_metrics = {
        "mae": metrics["MAE"],
        "rmse": metrics["RMSE"],
        "r2": metrics["R²"],
        "wape": metrics["WAPE (%)"],
    }
    if metadata.get("cv_residual_interval"):
        lower, upper = apply_residual_interval(
            result["Previsto"], metadata["cv_residual_interval"]
        )
        result["Limite inferior"] = lower
        result["Limite superior"] = upper
        result_metrics["interval_coverage"] = round(
            float(
                (
                    (result["Real"] >= result["Limite inferior"])
                    & (result["Real"] <= result["Limite superior"])
                ).mean()
                * 100
            ),
            2,
        )
        result_metrics["interval_mean_width"] = round(
            float((result["Limite superior"] - result["Limite inferior"]).mean()), 2
        )
    return result, result_metrics

def promote_model_to_production(run_id: int):
    """Salva o modelo escolhido como o modelo de produção e atualiza o banco."""
    init_db()
    prod_filepath = os.path.join(PRD_DIR, "production_model.pkl")
    meta_path = os.path.join(PRD_DIR, "production_metadata.json")
    staged_model = prod_filepath + ".tmp"
    staged_metadata = meta_path + ".tmp"

    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            run = conn.execute(
                "SELECT * FROM training_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if run is None:
                raise ValueError(f"Execução de treinamento não encontrada: {run_id}")
            if run["status"] != "candidate":
                raise ValueError("Somente execuções candidatas podem ser promovidas.")
            if run["granularity"] != "daily":
                raise ValueError("A promoção está habilitada somente para modelos diários.")
            if run["feature_version"] != FEATURE_VERSION:
                raise ValueError("A execução foi treinada com uma versão de features incompatível.")
            if not run["train_through_date"]:
                raise ValueError("A execução não registra a data final de treinamento.")
            if not run["holdout_end_date"]:
                raise ValueError("A execução não registra o fim do holdout.")

            candidate_path = run["model_path"]
            if not candidate_path or not os.path.isfile(candidate_path):
                raise FileNotFoundError("Artefato de candidato não encontrado.")
            try:
                model = joblib.load(candidate_path)
            except (OSError, EOFError, ImportError, ValueError, AttributeError, pickle.UnpicklingError) as exc:
                raise RuntimeError("O artefato do candidato está inválido ou incompatível.") from exc
            metadata = {
                "model_name": run["model_name"],
                "run_id": run_id,
                "metrics": {
                    "mae": run["mae"],
                    "rmse": run["rmse"],
                    "r2": run["r2"],
                    "wape": run["wape"],
                },
                "params": json.loads(run["params"] or "{}"),
                "granularity": run["granularity"],
                "source": run["source"] or "index_1",
                "feature_version": run["feature_version"],
                "train_through_date": run["train_through_date"],
                "holdout_end_date": run["holdout_end_date"],
                "cv_residual_interval": (
                    {
                        "coverage": 0.8,
                        "lower_error": run["cv_residual_q10"],
                        "upper_error": run["cv_residual_q90"],
                        "samples": run["cv_residual_count"],
                    }
                    if run["cv_residual_q10"] is not None
                    and run["cv_residual_q90"] is not None
                    else None
                ),
                "promoted_at": get_hora_brasil(),
            }
            joblib.dump(model, staged_model)
            with open(staged_metadata, "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4, ensure_ascii=False)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            archived_model = os.path.join(OLD_DIR, f"production_model_{timestamp}.pkl")
            archived_metadata = os.path.join(OLD_DIR, f"production_metadata_{timestamp}.json")
            had_model, had_metadata = os.path.exists(prod_filepath), os.path.exists(meta_path)
            if had_model:
                shutil.copy2(prod_filepath, archived_model)
            if had_metadata:
                shutil.copy2(meta_path, archived_metadata)

            replaced_model = False
            try:
                os.replace(staged_model, prod_filepath)
                replaced_model = True
                os.replace(staged_metadata, meta_path)
                conn.execute("UPDATE training_runs SET status = 'archived' WHERE status = 'production'")
                conn.execute(
                    "UPDATE training_runs SET status = 'production' WHERE id = ?", (run_id,)
                )
                conn.execute(
                    "INSERT INTO model_promotions (timestamp, run_id, action) VALUES (?, ?, 'promote')",
                    (get_hora_brasil(), run_id),
                )
                conn.commit()
            except (OSError, sqlite3.Error):
                if replaced_model:
                    if had_model:
                        shutil.copy2(archived_model, prod_filepath)
                    elif os.path.exists(prod_filepath):
                        os.remove(prod_filepath)
                if had_metadata:
                    shutil.copy2(archived_metadata, meta_path)
                elif os.path.exists(meta_path):
                    os.remove(meta_path)
                raise
    finally:
        for staged_path in (staged_model, staged_metadata):
            if os.path.exists(staged_path):
                os.remove(staged_path)
    return True


def restore_archived_model(archive_filename: str) -> None:
    if os.path.basename(archive_filename) != archive_filename or not archive_filename.endswith(".pkl"):
        raise ValueError("Nome de arquivo de rollback inválido.")

    archive_path = os.path.join(OLD_DIR, archive_filename)
    if not os.path.isfile(archive_path):
        raise FileNotFoundError(f"Modelo arquivado não encontrado: {archive_filename}")
    timestamp = archive_filename.removeprefix("production_model_").removesuffix(".pkl")
    archive_metadata_path = os.path.join(OLD_DIR, f"production_metadata_{timestamp}.json")
    if not os.path.isfile(archive_metadata_path):
        raise FileNotFoundError("Metadados do modelo arquivado não foram encontrados.")

    with open(archive_metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("feature_version") != FEATURE_VERSION or metadata.get("granularity") != "daily":
        raise ValueError("O modelo arquivado tem features ou granularidade incompatíveis.")
    run_id = metadata.get("run_id")
    try:
        joblib.load(archive_path)
    except (OSError, EOFError, ImportError, ValueError, AttributeError, pickle.UnpicklingError) as exc:
        raise RuntimeError("O artefato arquivado está inválido ou incompatível.") from exc

    init_db()
    prod_filepath = os.path.join(PRD_DIR, "production_model.pkl")
    prod_metadata_path = os.path.join(PRD_DIR, "production_metadata.json")
    staged_model = os.path.join(PRD_DIR, f".rollback_model_{uuid.uuid4().hex}.tmp")
    staged_metadata = os.path.join(PRD_DIR, f".rollback_metadata_{uuid.uuid4().hex}.tmp")

    try:
        shutil.copy2(archive_path, staged_model)
        shutil.copy2(archive_metadata_path, staged_metadata)
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            run = conn.execute(
                "SELECT * FROM training_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if run is None:
                raise ValueError("A execução associada ao modelo arquivado não existe no registro.")
            if (
                run["model_name"] != metadata.get("model_name")
                or run["granularity"] != metadata.get("granularity")
                or run["feature_version"] != metadata.get("feature_version")
                or run["source"] != metadata.get("source")
                or run["holdout_end_date"] != metadata.get("holdout_end_date")
            ):
                raise ValueError("Os metadados arquivados não correspondem à execução registrada.")
            if metadata.get("train_through_date") != run["train_through_date"]:
                raise ValueError("A data de treinamento arquivada não corresponde ao registro.")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            archived_model = os.path.join(OLD_DIR, f"production_model_{timestamp}.pkl")
            archived_metadata = os.path.join(OLD_DIR, f"production_metadata_{timestamp}.json")
            had_model, had_metadata = os.path.exists(prod_filepath), os.path.exists(prod_metadata_path)
            if had_model:
                shutil.copy2(prod_filepath, archived_model)
            if had_metadata:
                shutil.copy2(prod_metadata_path, archived_metadata)

            replaced_model = False
            try:
                os.replace(staged_model, prod_filepath)
                replaced_model = True
                os.replace(staged_metadata, prod_metadata_path)
                conn.execute("UPDATE training_runs SET status = 'archived' WHERE status = 'production'")
                conn.execute(
                    "UPDATE training_runs SET status = 'production' WHERE id = ?", (run_id,)
                )
                conn.execute(
                    "INSERT INTO model_promotions (timestamp, run_id, action) VALUES (?, ?, 'rollback')",
                    (get_hora_brasil(), run_id),
                )
                conn.commit()
            except (OSError, sqlite3.Error):
                if replaced_model:
                    if had_model:
                        shutil.copy2(archived_model, prod_filepath)
                    elif os.path.exists(prod_filepath):
                        os.remove(prod_filepath)
                if had_metadata:
                    shutil.copy2(archived_metadata, prod_metadata_path)
                elif os.path.exists(prod_metadata_path):
                    os.remove(prod_metadata_path)
                raise
    finally:
        for staged_path in (staged_model, staged_metadata):
            if os.path.exists(staged_path):
                os.remove(staged_path)

def predict_stock(
    demand_per_day: float,
    lead_time_days: int,
    safety_stock: float,
    stock_on_hand: float,
) -> dict:
    if demand_per_day < 0 or lead_time_days < 1 or safety_stock < 0 or stock_on_hand < 0:
        raise ValueError("Demanda, estoque e segurança devem ser não negativos; lead time deve ser positivo.")
    reorder_point = (demand_per_day * lead_time_days) + safety_stock
    order_quantity = max(0.0, reorder_point - stock_on_hand)
    return {
        "reorder_point": reorder_point,
        "demand_per_day": demand_per_day,
        "safety_stock": safety_stock,
        "stock_on_hand": stock_on_hand,
        "order_quantity": order_quantity,
        "alert": reorder_point > 0 and stock_on_hand <= reorder_point,
    }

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