import math
from collections.abc import Mapping
from typing import List, Optional


def build_improvement_recommendations(
    model_name: str,
    metrics: Mapping[str, object],
    params: Mapping[str, object],
    source_age_days: Optional[int] = None,
) -> List[str]:
    recommendations = []

    try:
        r2 = float(metrics.get("R²"))
    except (TypeError, ValueError):
        r2 = math.nan

    try:
        wape = float(metrics.get("WAPE (%)"))
    except (TypeError, ValueError):
        wape = math.nan

    try:
        wape_std = float(metrics.get("Desvio WAPE (%)"))
    except (TypeError, ValueError):
        wape_std = math.nan

    if math.isfinite(r2) and r2 < 0:
        recommendations.append(
            f"O R² médio é {r2:.4f}, abaixo de zero: nas janelas avaliadas, "
            "o erro quadrático superou a referência que prevê a média dos valores "
            "reais de cada janela. Isso não prova, por si só, que perdeu para um "
            "baseline treinável. Não promova o campeão apenas por estar em primeiro "
            "no ranking; compare o WAPE com os baselines."
        )
    elif math.isfinite(r2) and r2 < 0.3:
        recommendations.append(
            f"O R² médio é {r2:.4f}, indicando baixo poder explicativo. "
            "Inspecione os maiores erros por data e os picos de faturamento "
            "antes de aumentar a complexidade do modelo."
        )
    elif math.isfinite(r2):
        recommendations.append(
            f"O R² médio é {r2:.4f}. Confirme que o WAPE e o resultado em cada "
            "janela temporal também atendem ao objetivo do negócio."
        )

    if math.isfinite(wape):
        recommendations.append(
            f"O WAPE médio foi {wape:.2f}%. Use esse valor para comparar o campeão "
            "com as baselines e examine quais datas concentram os erros."
        )
    if math.isfinite(wape_std):
        recommendations.append(
            f"O desvio do WAPE entre as janelas foi {wape_std:.2f} pontos "
            "percentuais. Consulte os resultados por janela antes de concluir "
            "que o desempenho se mantém ao longo do tempo."
        )

    if model_name in {"XGBoost", "LightGBM", "Random Forest", "Gradient Boosting"}:
        tuning = []
        if "max_depth" in params:
            tuning.append(
                f"comparar a profundidade atual ({params['max_depth']}) com valores "
                "menores"
            )
        for key in ("min_samples_leaf", "min_child_samples"):
            if key in params:
                tuning.append(
                    f"testar folhas com mais observações que o valor atual "
                    f"({key}={params[key]})"
                )
                break
        if "learning_rate" in params:
            tuning.append(
                f"avaliar `learning_rate` ao redor do valor atual "
                f"({params['learning_rate']}) junto com `n_estimators`"
            )
        if tuning:
            recommendations.append(
                "Para este modelo de árvores, faça uma busca pequena e controlada: "
                + "; ".join(tuning)
                + ". Mantenha os mesmos cortes temporais para comparar."
            )
    elif model_name == "Prophet":
        recommendations.append(
            "No Prophet, compare sazonalidade aditiva e multiplicativa e varie "
            "changepoint_prior_scale em uma busca pequena, sempre com os mesmos "
            "cortes temporais."
        )
    elif model_name in {"Regressão Linear", "Ridge (L2)", "ElasticNet (Linear)"}:
        tunable = [key for key in ("alpha", "l1_ratio") if key in params]
        if tunable:
            recommendations.append(
                "Para este modelo linear, teste uma faixa curta de "
                + " e ".join(f"`{key}`" for key in tunable)
                + " e compare cada variação nas mesmas janelas temporais."
            )
    else:
        recommendations.append(
            "Este baseline não tem hiperparâmetros para ajustar. Mantenha-o como "
            "referência e, se os CSVs contiverem os campos necessários, teste "
            "agregações de transações, produtos ou meios de pagamento calculadas "
            "a partir deles; valide qualquer nova feature nos mesmos cortes temporais."
        )

    if source_age_days is not None and source_age_days > 30:
        recommendations.append(
            f"A fonte está {source_age_days} dias defasada. Atualize os próprios "
            "CSV(s) com registros recentes e repita a validação antes de usar "
            "o resultado como orientação operacional."
        )

    recommendations.append(
        "Preserve o holdout final sem usá-lo para escolher hiperparâmetros; "
        "consulte-o apenas para a avaliação final do modelo selecionado."
    )
    return recommendations
