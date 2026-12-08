import numpy as np
import pandas as pd


def build_daily_peak_profile(
    transactions: pd.DataFrame,
    target_col: str = "money",
    threshold_quantile: float = 0.9,
) -> tuple:
    if "date" not in transactions or target_col not in transactions:
        raise ValueError("As colunas de data e faturamento são obrigatórias.")
    if not 0 < threshold_quantile < 1:
        raise ValueError("O quantil de pico deve estar entre 0 e 1.")

    daily = transactions[["date", target_col]].copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    daily[target_col] = pd.to_numeric(daily[target_col], errors="coerce")
    if daily[["date", target_col]].isna().any().any():
        raise ValueError("Datas e valores de faturamento devem ser válidos.")
    if not np.isfinite(daily[target_col].to_numpy(dtype=float)).all():
        raise ValueError("Os valores de faturamento devem ser finitos.")

    daily = (
        daily.groupby("date")[target_col]
        .agg(faturamento="sum", transacoes="count")
        .reset_index()
    )
    if daily.empty:
        raise ValueError("Não há transações para analisar.")

    daily["ticket_medio"] = daily["faturamento"] / daily["transacoes"]
    threshold = float(daily["faturamento"].quantile(threshold_quantile))
    daily["is_peak"] = daily["faturamento"] >= threshold
    daily["tipo_dia"] = np.where(daily["is_peak"], "Dias de pico (P90+)", "Demais dias")
    daily["dia_semana"] = daily["date"].dt.day_name()

    comparison = (
        daily.groupby("tipo_dia", sort=False)
        .agg(
            dias=("date", "count"),
            faturamento_medio=("faturamento", "mean"),
            transacoes_medias=("transacoes", "mean"),
            ticket_medio=("faturamento", "sum"),
            transacoes_totais=("transacoes", "sum"),
        )
    )
    comparison["ticket_medio"] = (
        comparison["ticket_medio"] / comparison["transacoes_totais"]
    )
    comparison = comparison.drop(columns="transacoes_totais").reset_index()
    return daily, comparison, threshold
