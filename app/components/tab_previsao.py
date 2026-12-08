import json
import os
import pickle

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_real_data
from src.forecasting import (
    FEATURE_VERSION,
    MAX_FORECAST_STALENESS_DAYS,
    apply_residual_interval,
    recursive_daily_predictions,
)
from src.model_trainer import PRD_DIR, backtest_model
from src.product_forecasting import (
    InsufficientProductHistoryError,
    forecast_product_sales,
)


def render():
    st.header("📈 Previsão de Faturamento")
    st.markdown("Projeções diárias usando o modelo promovido e o mesmo pipeline de features do backtest.")

    meta_path = os.path.join(PRD_DIR, "production_metadata.json")
    model_path = os.path.join(PRD_DIR, "production_model.pkl")
    if not os.path.exists(meta_path) or not os.path.exists(model_path):
        st.error("Modelo ou metadados de produção ausentes. Treine e promova um modelo diário.")
        return

    try:
        with open(meta_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
        model = joblib.load(model_path)
    except (
        OSError,
        ValueError,
        EOFError,
        ImportError,
        AttributeError,
        pickle.UnpicklingError,
    ) as exc:
        st.error(f"Não foi possível carregar o modelo de produção: {exc}")
        return

    if metadata.get("feature_version") != FEATURE_VERSION:
        st.error("O modelo foi treinado com um schema antigo. Treine e promova novamente antes de prever.")
        return
    if metadata.get("granularity") != "daily":
        st.error("Este painel suporta somente modelos diários.")
        return
    source = metadata.get("source", "index_1")
    if source not in {"index_1", "index_2"}:
        st.error(f"Fonte inválida nos metadados do modelo: {source}")
        return

    df = load_real_data(source=source)
    if df.empty:
        st.warning(f"Sem dados em {source}.csv.")
        return

    model_name = metadata.get("model_name", "Desconhecido")
    st.info(
        f"Modelo em produção: **{model_name}** · Fonte: **{source}.csv** · "
        f"Promovido em: **{metadata.get('promoted_at', 'N/A')}**"
    )
    residual_interval = metadata.get("cv_residual_interval")
    if residual_interval:
        st.caption(
            "A faixa empírica nominal de 80% usa resíduos das três janelas de validação; "
            "não prevê a data de eventos ou picos, não é uma garantia para totais acumulados "
            "e sua cobertura deve ser conferida no holdout."
        )
    else:
        st.info("Este modelo não registra resíduos de validação; treine e promova novamente para obter uma faixa de incerteza.")
    st.warning(
        "Os dias sem registros são desconhecidos, não zero vendas. A projeção diária não aplica "
        "calendário de abertura/fechamento; valide essa premissa antes de usá-la operacionalmente."
    )

    st.subheader("Backtesting temporal")
    try:
        result, metrics = backtest_model(df, target_col="money", granularity="daily")
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        st.error(f"Backtesting indisponível: {exc}")
        return

    daily = df.groupby("date")["money"].sum().sort_index()
    cutoff = pd.to_datetime(result["Data"]).min()
    overview = go.Figure()
    overview.add_trace(go.Scatter(x=daily.index, y=daily.values, mode="lines", name="Real"))
    overview.add_vline(
        x=cutoff,
        line_width=2,
        line_dash="dash",
        line_color="#6F4E37",
        annotation_text="Início do holdout",
    )
    overview.update_layout(
        template="plotly_white",
        title="Histórico e holdout final",
        yaxis_title="Valor registrado (R$)",
        hovermode="x unified",
    )
    st.plotly_chart(overview, width="stretch")

    backtest = go.Figure()
    backtest.add_trace(
        go.Scatter(x=result["Data"], y=result["Real"], mode="lines", name="Real")
    )
    if "Limite inferior" in result:
        backtest.add_trace(
            go.Scatter(
                x=result["Data"],
                y=result["Limite inferior"],
                name="Limite inferior da faixa",
                line={"width": 0},
                showlegend=False,
            )
        )
        backtest.add_trace(
            go.Scatter(
                x=result["Data"],
                y=result["Limite superior"],
                name="Faixa empírica nominal de 80%",
                fill="tonexty",
                fillcolor="rgba(166, 123, 91, 0.18)",
                line={"width": 0},
            )
        )
    backtest.add_trace(
        go.Scatter(
            x=result["Data"],
            y=result["Previsto"],
            mode="lines",
            name="Previsto recursivo",
            line={"dash": "dot"},
        )
    )
    backtest.update_layout(
        template="plotly_white",
        title=f"Holdout final: real vs. previsto ({model_name})",
        yaxis_title="Valor registrado (R$)",
        hovermode="x unified",
    )
    st.plotly_chart(backtest, width="stretch")

    metric_columns = st.columns(4)
    metric_columns[0].metric("MAE", f"R$ {metrics['mae']}")
    metric_columns[1].metric("RMSE", f"R$ {metrics['rmse']}")
    metric_columns[2].metric("R²", str(metrics["r2"]))
    metric_columns[3].metric("WAPE", f"{metrics['wape']}%")
    if "interval_coverage" in metrics:
        interval_columns = st.columns(2)
        interval_columns[0].metric(
            "Cobertura observada da faixa",
            f"{metrics['interval_coverage']}%",
            help="Percentual do holdout final contido entre os limites empíricos.",
        )
        interval_columns[1].metric(
            "Largura média da faixa",
            f"R$ {metrics['interval_mean_width']}",
            help="Distância média entre os limites inferior e superior no holdout.",
        )

    with st.expander("Detalhes do holdout"):
        display = result.copy()
        display["Data"] = pd.to_datetime(display["Data"]).dt.strftime("%d/%m/%Y")
        formats = {"Real": "R$ {:.2f}", "Previsto": "R$ {:.2f}"}
        if "Limite inferior" in display:
            formats.update(
                {"Limite inferior": "R$ {:.2f}", "Limite superior": "R$ {:.2f}"}
            )
        st.dataframe(
            display.style.format(formats),
            hide_index=True,
            width="stretch",
        )

    daily_frame = daily.rename("money").reset_index()
    latest_date = pd.Timestamp(daily.index.max()).normalize()
    age_days = (pd.Timestamp.now().normalize() - latest_date).days

    st.subheader("Previsão de vendas registradas por produto")
    try:
        product_forecast, product_metrics = forecast_product_sales(df, horizon=30)
    except InsufficientProductHistoryError as exc:
        st.info(f"Previsão por produto indisponível: {exc}")
    except ValueError as exc:
        st.error(f"Não foi possível gerar a previsão por produto: {exc}")
    else:
        if age_days > MAX_FORECAST_STALENESS_DAYS:
            st.warning(
                f"Esta é uma projeção histórica, calculada após {latest_date:%d/%m/%Y}. "
                "Os dados estão desatualizados e não devem orientar compras atuais."
            )
        else:
            st.caption(
                f"Estimativa para os 30 dias após {latest_date:%d/%m/%Y}, "
                "com a fonte e o calendário de operação observados."
            )
        st.caption(
            "Cada linha do CSV é contada como um registro de venda do produto; "
            "o arquivo não contém uma coluna explícita de quantidade. "
            "Dias sem qualquer registro continuam desconhecidos."
        )

        product_chart = go.Figure()
        for product, product_rows in product_forecast.groupby("coffee_name"):
            product_chart.add_trace(
                go.Scatter(
                    x=product_rows["date"],
                    y=product_rows["forecast_sales_records"],
                    mode="lines",
                    name=product,
                )
            )
        product_chart.update_layout(
            template="plotly_white",
            title="Estimativa diária por produto",
            xaxis_title="Data",
            yaxis_title="Registros de venda esperados",
            hovermode="x unified",
        )
        st.plotly_chart(
            product_chart,
            width="stretch",
            alt="Estimativas diárias de registros de venda para cada produto nos próximos 30 dias.",
        )

        product_totals = (
            product_forecast.groupby("coffee_name", as_index=False)["forecast_sales_records"]
            .sum()
            .rename(columns={"forecast_sales_records": "estimated_sales_records_30d"})
            .merge(product_metrics, on="coffee_name", how="left")
            .rename(
                columns={
                    "coffee_name": "Produto",
                    "estimated_sales_records_30d": "Registros estimados (30 dias)",
                    "selected_model": "Método selecionado",
                    "holdout_mae": "MAE no holdout",
                    "holdout_wape_pct": "WAPE no holdout (%)",
                    "cv_mae_weekday_mean": "MAE CV - média por dia da semana",
                    "cv_mae_global_mean": "MAE CV - média geral",
                }
            )
        )
        st.dataframe(
            product_totals[
                [
                    "Produto",
                    "Registros estimados (30 dias)",
                    "Método selecionado",
                    "MAE no holdout",
                    "WAPE no holdout (%)",
                ]
            ].style.format(
                {
                    "Registros estimados (30 dias)": "{:.1f}",
                    "MAE no holdout": "{:.2f}",
                    "WAPE no holdout (%)": "{:.1f}%",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        if product_metrics["holdout_wape_pct"].gt(50).any():
            st.warning(
                "O holdout temporal mostra erro relativo acima de 50% em pelo menos "
                "um produto. Trate os valores como referência de cenário, não como "
                "quantidades garantidas."
            )

        with st.expander("Detalhes da validação por produto"):
            st.dataframe(
                product_totals[
                    [
                        "Produto",
                        "Método selecionado",
                        "MAE CV - média por dia da semana",
                        "MAE CV - média geral",
                        "MAE no holdout",
                        "WAPE no holdout (%)",
                    ]
                ].style.format(
                    {
                        "MAE CV - média por dia da semana": "{:.2f}",
                        "MAE CV - média geral": "{:.2f}",
                        "MAE no holdout": "{:.2f}",
                        "WAPE no holdout (%)": "{:.1f}%",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "A escolha entre média por dia da semana e média geral é feita "
                "nas três janelas temporais de validação. O holdout final permanece "
                "separado e avalia o método escolhido."
            )

    if age_days > MAX_FORECAST_STALENESS_DAYS:
        st.error(
            f"Os dados terminam em {latest_date:%d/%m/%Y} ({age_days} dias atrás). "
            "Com esses CSVs não é possível gerar uma previsão confiável para o período atual. "
            "Atualize a fonte antes de usar previsões em decisões operacionais."
        )
        st.session_state.pop("previsao_30d_df", None)
        st.session_state.pop("faturamento_previsto_30d", None)
        st.session_state.pop("ticket_medio", None)
        return

    st.subheader("Projeções após a última data disponível")
    history = daily.reindex(
        pd.date_range(daily.index.min(), latest_date, freq="D")
    )

    try:
        forecasts = {}
        for horizon in (7, 30):
            future_dates = pd.date_range(
                latest_date + pd.Timedelta(days=1), periods=horizon, freq="D"
            )
            values = recursive_daily_predictions(
                model,
                history,
                future_dates,
                prophet=model.__class__.__name__ == "Prophet",
            )
            forecast_data = {"Data": future_dates, "Faturamento_Previsto": values}
            if residual_interval:
                lower, upper = apply_residual_interval(values, residual_interval)
                forecast_data["Limite inferior"] = lower
                forecast_data["Cenário alto"] = upper
            forecasts[horizon] = pd.DataFrame(forecast_data)
    except ValueError as exc:
        st.error(f"Projeção indisponível: {exc}")
        return

    recent = daily_frame.tail(30)
    for horizon in (7, 30):
        forecast = forecasts[horizon]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=recent["date"],
                y=recent["money"],
                name="Histórico recente",
                line={"color": "#6F4E37"},
            )
        )
        if "Limite inferior" in forecast:
            fig.add_trace(
                go.Scatter(
                    x=forecast["Data"],
                    y=forecast["Limite inferior"],
                    name="Limite inferior da faixa",
                    line={"width": 0},
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast["Data"],
                    y=forecast["Cenário alto"],
                    name="Faixa empírica nominal de 80%",
                    fill="tonexty",
                    fillcolor="rgba(166, 123, 91, 0.18)",
                    line={"width": 0},
                )
            )
        fig.add_trace(
            go.Scatter(
                x=forecast["Data"],
                y=forecast["Faturamento_Previsto"],
                name="Previsão",
                line={"color": "#A67B5B", "dash": "dash"},
            )
        )
        fig.update_layout(
            template="plotly_white",
            title=f"Próximos {horizon} dias",
            yaxis_title="Valor registrado (R$)",
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch")
        st.metric(
            f"Total previsto ({horizon} dias)",
            f"R$ {forecast['Faturamento_Previsto'].sum():,.2f}",
        )

        with st.expander(f"Ver valores previstos ({horizon} dias)"):
            formats = {"Faturamento_Previsto": "R$ {:.2f}"}
            if "Limite inferior" in forecast:
                formats.update(
                    {"Limite inferior": "R$ {:.2f}", "Cenário alto": "R$ {:.2f}"}
                )
            st.dataframe(
                forecast.style.format(formats),
                hide_index=True,
                width="stretch",
            )

    st.session_state["previsao_30d_df"] = forecasts[30].copy()
    st.session_state["faturamento_previsto_30d"] = float(
        forecasts[30]["Faturamento_Previsto"].sum()
    )
    st.session_state["ticket_medio"] = float(df["money"].mean())
