from src.model_diagnostics import build_improvement_recommendations


def test_baseline_champion_gets_guidance_even_without_hyperparameters():
    recommendations = build_improvement_recommendations(
        "Média por dia da semana",
        {"R²": -0.2781, "WAPE (%)": 50.72, "Desvio WAPE (%)": 2.77},
        {},
    )

    text = " ".join(recommendations)
    assert "R² médio é -0.2781" in text
    assert "WAPE médio foi 50.72%" in text
    assert "não tem hiperparâmetros" in text
    assert "holdout final" in text


def test_tree_guidance_uses_selected_values_and_flags_stale_data():
    recommendations = build_improvement_recommendations(
        "XGBoost",
        {"R²": 0.1, "WAPE (%)": 32.5, "Desvio WAPE (%)": 11.0},
        {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 200},
        source_age_days=624,
    )

    text = " ".join(recommendations)
    assert "profundidade atual (6)" in text
    assert "learning_rate" in text
    assert "11.00 pontos percentuais" in text
    assert "624 dias defasada" in text


def test_recommendations_identify_linear_model_tunable_parameters():
    recommendations = build_improvement_recommendations(
        "ElasticNet (Linear)",
        {"R²": 0.4},
        {"alpha": 100.0, "l1_ratio": 0.1},
    )

    assert any("`alpha` e `l1_ratio`" in item for item in recommendations)
