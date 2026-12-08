import pandas as pd
import pytest

from src.sales_analytics import build_daily_peak_profile


def test_daily_peak_profile_compares_transaction_volume_and_ticket():
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    transactions = pd.DataFrame(
        {
            "date": list(dates[:9]) + [dates[-1]] * 10,
            "money": [float(value) for value in range(10, 100, 10)] + [10.0] * 10,
        }
    )

    daily, comparison, threshold = build_daily_peak_profile(transactions)

    peak = comparison.set_index("tipo_dia").loc["Dias de pico (P90+)"]
    assert threshold == pytest.approx(91.0)
    assert len(daily) == 10
    assert peak["dias"] == 1
    assert peak["transacoes_medias"] == 10
    assert peak["ticket_medio"] == pytest.approx(10.0)


def test_daily_peak_profile_rejects_invalid_quantile():
    transactions = pd.DataFrame(
        {"date": ["2025-01-01"], "money": [10.0]}
    )

    with pytest.raises(ValueError, match="entre 0 e 1"):
        build_daily_peak_profile(transactions, threshold_quantile=1.0)
