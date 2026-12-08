# app/components/tab_estoque.py
import math

import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_real_data
from src.forecasting import MAX_FORECAST_STALENESS_DAYS
from src.model_trainer import calcular_necessidade_estoque, predict_stock, BOM_CAFES
from src.product_forecasting import (
    InsufficientProductHistoryError,
    forecast_product_sales,
)

def render():
    st.header("📦 Gestão de Estoque Inteligente")
    st.markdown(
        "Compare a estimativa estatística de vendas por produto com um cenário manual "
        "e simule o consumo de insumos."
    )

    sales = load_real_data(source="index_1")
    product_forecast = None
    latest_date = None
    age_days = None
    if not sales.empty:
        latest_date = pd.to_datetime(sales["date"]).max().normalize()
        age_days = (pd.Timestamp.now().normalize() - latest_date).days
        try:
            product_forecast, product_metrics = forecast_product_sales(sales, horizon=30)
        except InsufficientProductHistoryError as exc:
            st.info(f"Previsão por produto indisponível: {exc}")
        except ValueError as exc:
            st.error(f"Não foi possível gerar a previsão por produto: {exc}")
        else:
            st.subheader("Previsão estatística por produto")
            st.caption(
                f"Fonte: index_1.csv · Dados até {latest_date:%d/%m/%Y} · "
                "horizonte de 30 dias após a última data observada."
            )
            st.warning(
                "Cada linha do CSV é contada como um registro de venda, usado como "
                "proxy de quantidade. Não há campo explícito de unidades nem calendário "
                "de funcionamento; dias sem registro não são tratados como zero."
            )
            if age_days > MAX_FORECAST_STALENESS_DAYS:
                st.error(
                    f"Os dados estão desatualizados ({age_days} dias). A projeção e os "
                    "cálculos de estoque baseados nela são históricos, apenas para "
                    "demonstração, e não devem orientar compras atuais."
                )

            forecast_totals = (
                product_forecast.groupby("coffee_name", as_index=False)[
                    "forecast_sales_records"
                ]
                .sum()
                .rename(
                    columns={
                        "coffee_name": "Produto",
                        "forecast_sales_records": "Registros estimados (30 dias)",
                    }
                )
            )
            forecast_chart = px.bar(
                forecast_totals,
                x="Registros estimados (30 dias)",
                y="Produto",
                orientation="h",
                title="Registros de venda estimados para os próximos 30 dias",
                color_discrete_sequence=["#6F4E37"],
                labels={
                    "Registros estimados (30 dias)": "Registros esperados",
                    "Produto": "Produto",
                },
            )
            forecast_chart.update_layout(
                template="plotly_white",
                showlegend=False,
            )
            st.plotly_chart(
                forecast_chart,
                width="stretch",
                alt="Estimativa de registros de venda por produto nos próximos 30 dias.",
            )

            metrics_display = product_metrics.rename(
                columns={
                    "coffee_name": "Produto",
                    "selected_model": "Método selecionado",
                    "holdout_mae": "MAE no holdout",
                    "holdout_wape_pct": "WAPE no holdout (%)",
                }
            )
            forecast_totals = forecast_totals.merge(
                metrics_display[
                    ["Produto", "Método selecionado", "MAE no holdout", "WAPE no holdout (%)"]
                ],
                on="Produto",
                how="left",
            )
            st.dataframe(
                forecast_totals.style.format(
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
                    "O erro relativo no holdout supera 50% em pelo menos um produto. "
                    "Use a previsão como cenário exploratório, não como pedido de compra "
                    "automático."
                )

            products_without_recipe = sorted(set(product_forecast["coffee_name"]) - set(BOM_CAFES))
            if products_without_recipe:
                st.info(
                    "Sem receita de insumos cadastrada para: "
                    f"{', '.join(products_without_recipe)}. Esses produtos aparecem na "
                    "previsão, mas não entram no cálculo de consumo."
                )
    else:
        st.error("Não foi possível calcular previsões: index_1.csv não contém dados.")

    st.divider()

    st.subheader("Cenário manual de vendas")
    st.caption(
        "Informe uma hipótese para os próximos 30 dias. A tabela manual permanece "
        "disponível como alternativa à estimativa estatística."
    )

    previsao_vendas = pd.DataFrame({
        "coffee_name": list(BOM_CAFES),
        "quantidade": [0] * len(BOM_CAFES),
    })
    
    previsao_vendas_edit = st.data_editor(
        previsao_vendas,
        column_config={
            "coffee_name": "Café",
            "quantidade": st.column_config.NumberColumn("Vendas Previstas", min_value=0, step=1)
        },
        hide_index=True,
        width="stretch",
        key="estoque_cenario_manual",
    )

    source_options = ["Cenário manual"]
    if product_forecast is not None:
        source_options.insert(0, "Previsão estatística por produto")
    default_source_index = 0
    if (
        len(source_options) > 1
        and age_days is not None
        and age_days > MAX_FORECAST_STALENESS_DAYS
    ):
        default_source_index = 1
    selected_source = st.selectbox(
        "Base para calcular a necessidade de insumos",
        source_options,
        index=default_source_index,
    )
    if selected_source == "Previsão estatística por produto" and age_days is not None:
        forecast_sales = (
            product_forecast.groupby("coffee_name", as_index=False)[
                "forecast_sales_records"
            ]
            .sum()
            .rename(
                columns={
                    "coffee_name": "coffee_name",
                    "forecast_sales_records": "quantidade",
                }
            )
        )
        sales_for_inventory = forecast_sales
    else:
        sales_for_inventory = previsao_vendas_edit

    st.divider()

    # --- 2. CÁLCULO DE INSUMOS NECESSÁRIOS ---
    st.subheader("🧾 Necessidade de Insumos para o Período")

    necessidade = calcular_necessidade_estoque(sales_for_inventory)

    with st.container(border=True):
        col_need1, col_need2, col_need3, col_need4, col_need5 = st.columns(5)
        col_need1.metric("Café", f"{necessidade['Café (kg)'][0]} kg")
        col_need2.metric("Leite", f"{necessidade['Leite (L)'][0]} L")
        col_need3.metric("Açúcar", f"{necessidade['Açúcar (kg)'][0]} kg")
        col_need4.metric("Copos", f"{math.ceil(necessidade['Copos'][0])} un")
        col_need5.metric("Tampas", f"{math.ceil(necessidade['Tampas'][0])} un")

        st.info(
            f"Consumo estimado para 30 dias, calculado com base em: **{selected_source}**. "
            "Copos e tampas são arredondados para cima para representar unidades inteiras."
        )

    st.divider()

    # --- 3. PONTO DE PEDIDO (LEAD TIME E ESTOQUE DE SEGURANÇA) ---
    st.subheader("⚠️ Gestão de Ponto de Pedido (Lead Time)")
    st.markdown("Informe o estoque atual e o tempo de entrega do fornecedor para calcular o ponto de pedido.")

    col_p1, col_p2 = st.columns(2)

    with col_p1:
        st.markdown("**Estoque Atual (Insumos)**")
        estoque_cafe = st.number_input("Café em Estoque (kg)", min_value=0.0, value=0.0, step=1.0)
        estoque_leite = st.number_input("Leite em Estoque (L)", min_value=0.0, value=0.0, step=1.0)
        estoque_acucar = st.number_input("Açúcar em Estoque (kg)", min_value=0.0, value=0.0, step=0.5)

    with col_p2:
        st.markdown("**Parâmetros do Fornecedor**")
        lead_time_dias = st.number_input("Lead Time de Entrega (dias)", min_value=1, value=7, step=1)
        safety_stock_pct = st.slider("Margem de Segurança (%)", min_value=10, max_value=50, value=20, step=5)

    # Demanda e segurança são expressas nas mesmas unidades dos insumos.
    demanda_diaria_cafe = necessidade['Café (kg)'][0] / 30
    demanda_diaria_leite = necessidade['Leite (L)'][0] / 30
    demanda_diaria_acucar = necessidade['Açúcar (kg)'][0] / 30
    stock_cafe = predict_stock(
        demanda_diaria_cafe, lead_time_dias,
        demanda_diaria_cafe * lead_time_dias * safety_stock_pct / 100, estoque_cafe,
    )
    stock_leite = predict_stock(
        demanda_diaria_leite, lead_time_dias,
        demanda_diaria_leite * lead_time_dias * safety_stock_pct / 100, estoque_leite,
    )
    stock_acucar = predict_stock(
        demanda_diaria_acucar, lead_time_dias,
        demanda_diaria_acucar * lead_time_dias * safety_stock_pct / 100, estoque_acucar,
    )

    st.markdown("#### 🚨 Alertas de Compra")
    col_alert1, col_alert2, col_alert3 = st.columns(3)

    with col_alert1:
        st.metric("Ponto de Pedido - Café", f"{round(stock_cafe['reorder_point'], 2)} kg")
        if stock_cafe["alert"]:
            st.error(f"🔴 Cenário abaixo do ponto de pedido. Repor {round(stock_cafe['order_quantity'], 2)} kg")
        else:
            st.success("🟢 Estoque OK")

    with col_alert2:
        st.metric("Ponto de Pedido - Leite", f"{round(stock_leite['reorder_point'], 2)} L")
        if stock_leite["alert"]:
            st.error(f"🔴 Cenário abaixo do ponto de pedido. Repor {round(stock_leite['order_quantity'], 2)} L")
        else:
            st.success("🟢 Estoque OK")

    with col_alert3:
        st.metric("Ponto de Pedido - Açúcar", f"{round(stock_acucar['reorder_point'], 2)} kg")
        if stock_acucar["alert"]:
            st.error(f"🔴 Cenário abaixo do ponto de pedido. Repor {round(stock_acucar['order_quantity'], 2)} kg")
        else:
            st.success("🟢 Estoque OK")

    st.divider()

    # --- 4. GRÁFICO DE CONSUMO POR PRODUTO ---
    st.subheader("📈 Distribuição do Consumo de Insumos por Produto")

    dados_grafico = []
    for _, row in sales_for_inventory.iterrows():
        cafe = row['coffee_name']
        qtd = row['quantidade']
        if cafe in BOM_CAFES:
            dados_grafico.append({
                'Café': cafe,
                'Café (kg)': (BOM_CAFES[cafe]['cafe'] * qtd) / 1000,
                'Leite (L)': (BOM_CAFES[cafe]['leite'] * qtd) / 1000
            })

    df_grafico = pd.DataFrame(dados_grafico)

    fig = px.bar(
        df_grafico,
        x='Café',
        y=['Café (kg)', 'Leite (L)'],
        title="Consumo de Insumos por Tipo de Café",
        barmode='group',
        color_discrete_sequence=['#6F4E37', '#D2B48C']
    )
    fig.update_layout(template="plotly_white", yaxis_title="Quantidade", xaxis_title=None)
    st.plotly_chart(
        fig,
        width="stretch",
        alt="Consumo estimado de café e leite por produto no cenário selecionado.",
    )