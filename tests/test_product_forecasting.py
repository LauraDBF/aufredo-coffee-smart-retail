import numpy as np
import pandas as pd
import pytest

from src.product_forecasting import (
    MIN_PRODUCT_OBSERVED_DAYS,
    InsufficientProductHistoryError,
    build_daily_product_sales,
    forecast_product_sales,
)


def test_daily_product_sales_uses_zero_only_on_dates_with_other_sales():
    raw = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-01", "2025-01-03"],
            "coffee_name": ["Latte", "Americano", "Latte"],
        }
    )

    daily = build_daily_product_sales(raw)

    assert list(daily.index) == [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-03")]
    assert daily.loc[pd.Timestamp("2025-01-01"), "Latte"] == 1
    assert daily.loc[pd.Timestamp("2025-01-01"), "Americano"] == 1
    assert daily.loc[pd.Timestamp("2025-01-03"), "Americano"] == 0
    assert pd.Timestamp("2025-01-02") not in daily.index


def test_product_forecast_requires_enough_observed_dates_for_temporal_validation():
    dates = pd.date_range("2025-01-01", periods=MIN_PRODUCT_OBSERVED_DAYS - 1, freq="D")
    raw = pd.DataFrame({"date": dates, "coffee_name": "Latte"})

    with pytest.raises(InsufficientProductHistoryError, match="validação temporal"):
        forecast_product_sales(raw)


def test_product_forecast_selects_per_item_and_returns_nonnegative_horizon():
    dates = pd.date_range("2024-01-01", periods=MIN_PRODUCT_OBSERVED_DAYS, freq="D")
    raw = pd.DataFrame(
        {
            "date": dates,
            "coffee_name": np.where(dates.dayofweek < 5, "Latte", "Americano"),
        }
    )

    forecast, metrics = forecast_product_sales(raw, horizon=14)

    assert len(forecast) == 28
    assert forecast["date"].min() == dates[-1] + pd.Timedelta(days=1)
    assert forecast["date"].max() == dates[-1] + pd.Timedelta(days=14)
    assert set(forecast["coffee_name"]) == {"Latte", "Americano"}
    assert (forecast["forecast_sales_records"] >= 0).all()
    assert metrics["selected_model"].notna().all()
    assert metrics["holdout_mae"].map(np.isfinite).all()
