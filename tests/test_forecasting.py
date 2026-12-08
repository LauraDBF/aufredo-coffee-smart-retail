import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

import src.model_trainer as trainer
import src.observability_db as observability_db
from src.forecasting import (
    apply_residual_interval,
    build_daily_training_data,
    empirical_residual_interval,
    expanding_window_splits,
    recursive_daily_predictions,
    regression_metrics,
)
from src.models.baseline_models import TrainingMeanModel, WeekdayMeanModel


class LagOneModel:
    def predict(self, features):
        return features["lag_1"].to_numpy()


def test_missing_calendar_dates_are_not_filled_with_zero():
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=20, freq="D").delete(10),
            "money": np.arange(1, 20, dtype=float),
        }
    )

    daily = build_daily_training_data(raw)

    assert pd.Timestamp("2025-01-11") not in set(daily["date"])
    assert not (daily["y"] == 0).any()


def test_recursive_forecast_rejects_unknown_recent_days():
    history = pd.Series(
        [10.0, 20.0, np.nan, 40.0, 50.0, 60.0, 70.0],
        index=pd.date_range("2025-01-01", periods=7, freq="D"),
    )

    with pytest.raises(ValueError, match="dias sem observação"):
        recursive_daily_predictions(
            LagOneModel(),
            history,
            pd.date_range("2025-01-08", periods=1, freq="D"),
        )


def test_wape_is_undefined_when_all_actuals_are_zero():
    metrics = regression_metrics([0.0, 0.0], [1.0, 2.0])

    assert np.isnan(metrics["WAPE (%)"])


def test_empirical_residual_interval_is_asymmetric_and_clips_negative_revenue():
    interval = empirical_residual_interval([-20.0, -10.0, 0.0, 10.0, 30.0])

    assert interval["coverage"] == 0.8
    assert interval["samples"] == 5
    assert interval["lower_error"] == pytest.approx(-16.0)
    assert interval["upper_error"] == pytest.approx(22.0)
    lower, upper = apply_residual_interval([10.0, 100.0], interval)
    np.testing.assert_allclose(lower, [0.0, 84.0])
    np.testing.assert_allclose(upper, [32.0, 122.0])


def test_empirical_residual_interval_rejects_invalid_coverage():
    with pytest.raises(ValueError, match="entre 0 e 1"):
        empirical_residual_interval([1.0], coverage=1.0)


def test_training_mean_baseline_predicts_only_from_training_targets():
    model = TrainingMeanModel().fit([10.0, 20.0, 30.0])

    np.testing.assert_array_equal(model.predict(pd.DataFrame(index=range(2))), [20.0, 20.0])


def test_weekday_mean_uses_the_global_mean_for_unseen_weekdays():
    model = WeekdayMeanModel().fit(
        pd.DataFrame({"day_of_week": [1, 1, 2]}),
        [10.0, 20.0, 50.0],
    )

    predictions = model.predict(pd.DataFrame({"day_of_week": [1, 3]}))

    np.testing.assert_allclose(predictions, [15.0, 80 / 3])


def test_expanding_splits_leave_the_final_holdout_untouched():
    splits = expanding_window_splits(200, horizon=30, n_splits=3)

    assert splits == [(80, 110), (110, 140), (140, 170)]
    assert splits[-1][1] == 200 - 30


def test_candidate_promotion_backtest_and_rollback_are_consistent(tmp_path, monkeypatch):
    database_path = tmp_path / "model_observability.db"
    candidates_dir = tmp_path / "candidates"
    production_dir = tmp_path / "prd"
    archive_dir = tmp_path / "old"
    for path in (candidates_dir, production_dir, archive_dir):
        path.mkdir()

    monkeypatch.setattr(observability_db, "DB_PATH", str(database_path))
    monkeypatch.setattr(trainer, "DB_PATH", str(database_path))
    monkeypatch.setattr(trainer, "CANDIDATE_DIR", str(candidates_dir))
    monkeypatch.setattr(trainer, "PRD_DIR", str(production_dir))
    monkeypatch.setattr(trainer, "OLD_DIR", str(archive_dir))

    dates = pd.date_range("2024-01-01", periods=180, freq="D")
    raw = pd.DataFrame(
        {
            "date": dates,
            "money": 100.0 + np.arange(len(dates)) + 10 * np.sin(np.arange(len(dates)) / 7),
            "source_file": "index_1.csv",
        }
    )
    config = {"Naive (dia anterior)": {}}

    trainer.train_and_compare_models_daily(raw, models_config=config)
    with sqlite3.connect(database_path) as connection:
        first_run_id = connection.execute(
            "SELECT id FROM training_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
    trainer.promote_model_to_production(first_run_id)

    backtest, backtest_metrics = trainer.backtest_model(raw)
    assert len(backtest) == 30
    assert {"Limite inferior", "Limite superior"}.issubset(backtest.columns)
    assert (backtest["Limite inferior"] <= backtest["Limite superior"]).all()
    assert 0 <= backtest_metrics["interval_coverage"] <= 100
    assert backtest_metrics["interval_mean_width"] > 0
    with open(production_dir / "production_metadata.json", encoding="utf-8") as file:
        first_metadata = json.load(file)
    assert first_metadata["cv_residual_interval"]["samples"] == 90
    assert backtest["Data"].min() > pd.Timestamp(first_metadata["train_through_date"])
    assert backtest["Data"].max() == pd.Timestamp(first_metadata["holdout_end_date"])

    trainer.train_and_compare_models_daily(raw, models_config=config)
    with sqlite3.connect(database_path) as connection:
        second_run_id = connection.execute(
            "SELECT id FROM training_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
    trainer.promote_model_to_production(second_run_id)

    archived_model = next(archive_dir.glob("production_model_*.pkl"))
    trainer.restore_archived_model(archived_model.name)

    with open(production_dir / "production_metadata.json", encoding="utf-8") as file:
        assert json.load(file)["run_id"] == first_run_id
