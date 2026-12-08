from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURE_VERSION = 3
MAX_FORECAST_STALENESS_DAYS = 30

DAILY_FEATURES = [
    "day_of_week",
    "month",
    "day",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
]


def build_daily_training_data(df_raw: pd.DataFrame, target_col: str = "money") -> pd.DataFrame:
    if target_col not in df_raw:
        raise ValueError(f"Coluna alvo não encontrada: {target_col}")
    if "date" not in df_raw:
        raise ValueError("A coluna 'date' é obrigatória para previsão diária.")

    daily = df_raw[["date", target_col]].copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    daily[target_col] = pd.to_numeric(daily[target_col], errors="coerce")
    if daily[["date", target_col]].isna().any().any():
        raise ValueError("A série contém datas ou valores-alvo inválidos.")

    daily = daily.groupby("date")[target_col].sum().sort_index()
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    frame = pd.DataFrame(index=calendar)
    frame.index.name = "date"
    frame["y"] = daily.reindex(calendar)

    frame["day_of_week"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["day"] = frame.index.day
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["lag_1"] = frame["y"].shift(1)
    frame["lag_7"] = frame["y"].shift(7)
    frame["rolling_mean_7"] = frame["y"].shift(1).rolling(window=7, min_periods=7).mean()

    return frame.reset_index().dropna(subset=["y"] + DAILY_FEATURES).reset_index(drop=True)


def recursive_daily_predictions(
    model,
    history: pd.Series,
    future_dates: pd.DatetimeIndex,
    prophet: bool = False,
) -> np.ndarray:
    dates = pd.DatetimeIndex(future_dates).normalize()
    if prophet:
        return np.asarray(model.predict(pd.DataFrame({"ds": dates}))["yhat"], dtype=float)

    values = history.copy()
    predictions = []
    for current_date in dates:
        prior_dates = pd.date_range(end=current_date - pd.Timedelta(days=1), periods=7, freq="D")
        prior_values = values.reindex(prior_dates)
        if prior_values.isna().any():
            raise ValueError(
                f"Não é possível gerar features completas para {current_date.date()}: "
                "há dias sem observação no histórico recente. Defina o calendário operacional."
            )

        features = pd.DataFrame(
            [{
                "day_of_week": current_date.dayofweek,
                "month": current_date.month,
                "day": current_date.day,
                "is_weekend": int(current_date.dayofweek >= 5),
                "lag_1": float(prior_values.iloc[-1]),
                "lag_7": float(prior_values.iloc[0]),
                "rolling_mean_7": float(prior_values.mean()),
            }],
            columns=DAILY_FEATURES,
        )
        prediction = float(np.asarray(model.predict(features)).reshape(-1)[0])
        predictions.append(prediction)
        values.loc[current_date] = prediction

    return np.asarray(predictions, dtype=float)


def regression_metrics(y_true, y_pred) -> dict:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.size == 0 or actual.size != predicted.size:
        raise ValueError("As séries real e prevista devem ter o mesmo tamanho e não podem estar vazias.")

    absolute_errors = np.abs(actual - predicted)
    nonzero = actual != 0
    mape = np.mean(absolute_errors[nonzero] / np.abs(actual[nonzero])) * 100 if nonzero.any() else np.nan
    wape = np.sum(absolute_errors) / np.sum(np.abs(actual)) * 100 if np.sum(np.abs(actual)) else np.nan
    return {
        "MAE": round(float(mean_absolute_error(actual, predicted)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(actual, predicted))), 2),
        "R²": round(float(r2_score(actual, predicted)), 4) if actual.size > 1 else np.nan,
        "MAPE (%)": round(float(mape), 2) if np.isfinite(mape) else np.nan,
        "WAPE (%)": round(float(wape), 2) if np.isfinite(wape) else np.nan,
        "Viés (R$)": round(float(np.mean(predicted - actual)), 2),
    }


def empirical_residual_interval(residuals, coverage: float = 0.8) -> dict:
    errors = np.asarray(residuals, dtype=float)
    if errors.size == 0:
        raise ValueError("A série de resíduos não pode estar vazia.")
    if not 0 < coverage < 1:
        raise ValueError("A cobertura do intervalo deve estar entre 0 e 1.")
    if not np.isfinite(errors).all():
        raise ValueError("Os resíduos devem conter apenas valores finitos.")

    tail_probability = (1 - coverage) / 2
    return {
        "coverage": float(coverage),
        "lower_error": float(np.quantile(errors, tail_probability)),
        "upper_error": float(np.quantile(errors, 1 - tail_probability)),
        "samples": int(errors.size),
    }


def apply_residual_interval(predictions, interval: dict) -> tuple:
    predicted = np.asarray(predictions, dtype=float)
    lower_error = float(interval["lower_error"])
    upper_error = float(interval["upper_error"])
    if not np.isfinite(predicted).all() or not np.isfinite([lower_error, upper_error]).all():
        raise ValueError("Previsões e limites residuais devem conter apenas valores finitos.")
    if lower_error > upper_error:
        raise ValueError("O limite residual inferior não pode superar o limite superior.")

    lower = np.maximum(0, predicted + lower_error)
    upper = np.maximum(lower, predicted + upper_error)
    return lower, upper


def expanding_window_splits(
    n_rows: int,
    horizon: int = 30,
    n_splits: int = 3,
    initial_train_rows: int = 30,
):
    if horizon < 1 or n_splits < 1 or initial_train_rows < 1:
        raise ValueError("Horizonte, número de janelas e histórico inicial devem ser positivos.")
    first_end = n_rows - (n_splits + 1) * horizon
    if first_end < initial_train_rows:
        raise ValueError(
            f"Histórico insuficiente para {n_splits} janelas de {horizon} observações "
            f"e holdout; a janela inicial precisa conter ao menos {initial_train_rows} observações."
        )

    return [
        (first_end + i * horizon, first_end + (i + 1) * horizon)
        for i in range(n_splits)
    ]
