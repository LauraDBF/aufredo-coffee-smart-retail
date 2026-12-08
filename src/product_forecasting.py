from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting import expanding_window_splits


PRODUCT_CV_HORIZON = 30
PRODUCT_CV_SPLITS = 3
PRODUCT_MIN_TRAIN_DATES = 150
MIN_PRODUCT_OBSERVED_DAYS = (
    PRODUCT_MIN_TRAIN_DATES + (PRODUCT_CV_SPLITS + 1) * PRODUCT_CV_HORIZON
)


class InsufficientProductHistoryError(ValueError):
    """Raised when product history cannot support temporal validation."""


def build_daily_product_sales(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"date", "coffee_name"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing_columns)}")

    sales = df[["date", "coffee_name"]].copy()
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce").dt.normalize()
    sales["coffee_name"] = sales["coffee_name"].astype("string").str.strip()
    invalid_rows = sales["date"].isna() | sales["coffee_name"].isna() | sales["coffee_name"].eq("")
    if invalid_rows.any():
        raise ValueError("A série contém datas ou nomes de produto ausentes/inválidos.")

    daily = sales.groupby(["date", "coffee_name"]).size().unstack(fill_value=0)
    daily = daily.sort_index().reindex(sorted(daily.columns), axis=1)
    daily.index.name = "date"
    return daily.astype(float)


def _predict_strategy(
    train: pd.DataFrame,
    target_dates: pd.DatetimeIndex,
    strategy: str,
) -> pd.DataFrame:
    global_means = train.mean(axis=0)
    if strategy == "global_mean":
        values = np.broadcast_to(global_means.to_numpy(), (len(target_dates), len(train.columns)))
        return pd.DataFrame(values, index=target_dates, columns=train.columns)
    if strategy != "weekday_mean":
        raise ValueError(f"Estratégia de previsão desconhecida: {strategy}")

    predictions = pd.DataFrame(index=target_dates, columns=train.columns, dtype=float)
    train_weekdays = train.index.dayofweek
    for weekday in range(7):
        matching_dates = target_dates[target_dates.dayofweek == weekday]
        if matching_dates.empty:
            continue
        matching_history = train.loc[train_weekdays == weekday]
        weekday_means = matching_history.mean(axis=0) if not matching_history.empty else global_means
        predictions.loc[matching_dates, :] = weekday_means.to_numpy()

    return predictions.clip(lower=0)


def _predict_selected_strategies(
    train: pd.DataFrame,
    target_dates: pd.DatetimeIndex,
    selected_strategies: pd.Series,
) -> pd.DataFrame:
    predictions = pd.DataFrame(index=target_dates, columns=train.columns, dtype=float)
    for strategy in selected_strategies.unique():
        products = selected_strategies.index[selected_strategies == strategy].tolist()
        predictions.loc[:, products] = _predict_strategy(
            train[products], target_dates, strategy
        ).to_numpy()
    return predictions.clip(lower=0)


def forecast_product_sales(
    df: pd.DataFrame,
    horizon: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if horizon < 1:
        raise ValueError("O horizonte da previsão deve ser positivo.")

    daily_sales = build_daily_product_sales(df)
    if len(daily_sales) < MIN_PRODUCT_OBSERVED_DAYS:
        raise InsufficientProductHistoryError(
            f"São necessárias ao menos {MIN_PRODUCT_OBSERVED_DAYS} datas com vendas "
            f"registradas para validação temporal; foram encontradas {len(daily_sales)}."
        )

    cv_splits = expanding_window_splits(
        len(daily_sales),
        horizon=PRODUCT_CV_HORIZON,
        n_splits=PRODUCT_CV_SPLITS,
        initial_train_rows=PRODUCT_MIN_TRAIN_DATES,
    )
    strategies = ("weekday_mean", "global_mean")
    cv_absolute_errors = {
        strategy: {product: [] for product in daily_sales.columns}
        for strategy in strategies
    }

    for train_end, validation_end in cv_splits:
        train = daily_sales.iloc[:train_end]
        actual = daily_sales.iloc[train_end:validation_end]
        for strategy in strategies:
            predicted = _predict_strategy(train, actual.index, strategy)
            for product in daily_sales.columns:
                errors = np.abs(actual[product].to_numpy() - predicted[product].to_numpy())
                cv_absolute_errors[strategy][product].extend(errors.tolist())

    cv_mae = {
        strategy: {
            product: float(np.mean(errors))
            for product, errors in product_errors.items()
        }
        for strategy, product_errors in cv_absolute_errors.items()
    }
    selected_strategies = pd.Series(
        {
            product: (
                "weekday_mean"
                if cv_mae["weekday_mean"][product] <= cv_mae["global_mean"][product]
                else "global_mean"
            )
            for product in daily_sales.columns
        }
    )

    holdout = daily_sales.iloc[-PRODUCT_CV_HORIZON:]
    holdout_train = daily_sales.iloc[:-PRODUCT_CV_HORIZON]
    holdout_predictions = _predict_selected_strategies(
        holdout_train, holdout.index, selected_strategies
    )
    metrics = []
    model_names = {
        "weekday_mean": "Média por dia da semana",
        "global_mean": "Média geral do produto",
    }
    for product in daily_sales.columns:
        actual = holdout[product].to_numpy()
        predicted = holdout_predictions[product].to_numpy()
        absolute_error = np.abs(actual - predicted)
        actual_total = float(np.abs(actual).sum())
        wape = float(absolute_error.sum() / actual_total * 100) if actual_total else np.nan
        selected = selected_strategies[product]
        metrics.append(
            {
                "coffee_name": product,
                "selected_model": model_names[selected],
                "cv_mae_weekday_mean": cv_mae["weekday_mean"][product],
                "cv_mae_global_mean": cv_mae["global_mean"][product],
                "holdout_mae": float(absolute_error.mean()),
                "holdout_wape_pct": wape,
                "holdout_actual_sales_records": int(actual_total),
            }
        )

    future_dates = pd.date_range(
        daily_sales.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    forecast = _predict_selected_strategies(
        daily_sales, future_dates, selected_strategies
    ).rename_axis("date").stack().rename("forecast_sales_records").reset_index()
    forecast = forecast.rename(columns={"level_1": "coffee_name"})

    return forecast, pd.DataFrame(metrics)
