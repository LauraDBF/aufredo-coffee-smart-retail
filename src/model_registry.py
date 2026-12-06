# src/model_registry.py
from src.models.linear_models import LinearModelWrapper
from src.models.tree_models import TreeModelWrapper
from src.models.prophet_model import ProphetWrapper
from src.models.lightgbm_model import LightGBMWrapper

MODELOS_DISPONIVEIS = {
    "XGBoost": {
        "wrapper": TreeModelWrapper('xgboost'),
        "default_params": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05},
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01}
        }
    },
    "LightGBM": {
        "wrapper": LightGBMWrapper(),
        "default_params": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05},
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01}
        }
    },
    "Gradient Boosting": {
        "wrapper": TreeModelWrapper('gradient_boosting'),
        "default_params": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05},
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01}
        }
    },
    "Random Forest": {
        "wrapper": TreeModelWrapper('random_forest'),
        "default_params": {"n_estimators": 300, "max_depth": 10},
        "param_ranges": {
            "n_estimators": {"min": 100, "max": 2000, "step": 100}, # Aumentado para 2000
            "max_depth": {"min": 3, "max": 30, "step": 1}          # Aumentado para 30
        }
    },
    "ElasticNet (Linear)": {
        "wrapper": LinearModelWrapper('elasticnet'),
        "default_params": {"alpha": 1.0, "l1_ratio": 0.5},
        "param_ranges": {
            "alpha": {"min": 0.01, "max": 10.0, "step": 0.1},
            "l1_ratio": {"min": 0.1, "max": 1.0, "step": 0.1}
        }
    },
    "Ridge (L2)": {
        "wrapper": LinearModelWrapper('ridge'),
        "default_params": {"alpha": 1.0},
        "param_ranges": {
            "alpha": {"min": 0.1, "max": 50.0, "step": 0.1} # Aumentado para 50
        }
    },
    "Prophet": {
        "wrapper": ProphetWrapper(),
        "default_params": {"seasonality_mode": "multiplicative", "weekly_seasonality": True, "changepoint_prior_scale": 0.05},
        "param_ranges": {
            "changepoint_prior_scale": {"min": 0.01, "max": 1.0, "step": 0.01} # Aumentado para 1.0
        }
    }
}