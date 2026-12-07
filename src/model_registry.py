# src/model_registry.py
from src.models.linear_models import LinearModelWrapper
from src.models.tree_models import TreeModelWrapper
from src.models.prophet_model import ProphetWrapper
from src.models.lightgbm_model import LightGBMWrapper

MODELOS_DISPONIVEIS = {
    "XGBoost": {
        "wrapper": TreeModelWrapper('xgboost'),
        "default_params": {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 1, "gamma": 0.0,
            "reg_alpha": 0.0, "reg_lambda": 1.0
        },
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01},
            "subsample": {"min": 0.5, "max": 1.0, "step": 0.1},
            "colsample_bytree": {"min": 0.5, "max": 1.0, "step": 0.1},
            "min_child_weight": {"min": 1, "max": 10, "step": 1}, # NOVO
            "gamma": {"min": 0.0, "max": 5.0, "step": 0.1},      # NOVO
            "reg_alpha": {"min": 0.0, "max": 10.0, "step": 0.1},
            "reg_lambda": {"min": 0.0, "max": 10.0, "step": 0.1}
        }
    },
    "LightGBM": {
        "wrapper": LightGBMWrapper(),
        "default_params": {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_samples": 20, "reg_alpha": 0.0, "reg_lambda": 1.0
        },
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01},
            "subsample": {"min": 0.5, "max": 1.0, "step": 0.1},
            "colsample_bytree": {"min": 0.5, "max": 1.0, "step": 0.1},
            "min_child_samples": {"min": 5, "max": 50, "step": 5}, # NOVO
            "reg_alpha": {"min": 0.0, "max": 10.0, "step": 0.1},
            "reg_lambda": {"min": 0.0, "max": 10.0, "step": 0.1}
        }
    },
    "Gradient Boosting": {
        "wrapper": TreeModelWrapper('gradient_boosting'),
        "default_params": {
            "n_estimators": 200, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 1.0, "min_samples_split": 2, "min_samples_leaf": 1,
            "max_features": None
        },
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01},
            "subsample": {"min": 0.5, "max": 1.0, "step": 0.1},
            "min_samples_split": {"min": 2, "max": 20, "step": 1},
            "min_samples_leaf": {"min": 1, "max": 10, "step": 1}
            # max_features é string/None, então deixamos de fora do slider
        }
    },
    "Random Forest": {
        "wrapper": TreeModelWrapper('random_forest'),
        "default_params": {
            "n_estimators": 300, "max_depth": 10,
            "min_samples_split": 2, "min_samples_leaf": 1,
            "max_features": "sqrt", "bootstrap": True
        },
        "param_ranges": {
            "n_estimators": {"min": 100, "max": 2000, "step": 50},
            "max_depth": {"min": 3, "max": 30, "step": 1},
            "min_samples_split": {"min": 2, "max": 20, "step": 1},
            "min_samples_leaf": {"min": 1, "max": 10, "step": 1}
            # max_features e bootstrap são tipos diferentes (string/bool), 
            # não entram no slider numérico simples.
        }
    },
    "ElasticNet (Linear)": {
        "wrapper": LinearModelWrapper('elasticnet'),
        "default_params": {"alpha": 1.0, "l1_ratio": 0.5, "max_iter": 1000, "tol": 1e-4},
        "param_ranges": {
            "alpha": {"min": 0.01, "max": 10.0, "step": 0.1},
            "l1_ratio": {"min": 0.1, "max": 1.0, "step": 0.1}
            # max_iter e tol são para convergência, não impactam a performance final
        }
    },
    "Ridge (L2)": {
        "wrapper": LinearModelWrapper('ridge'),
        "default_params": {"alpha": 1.0, "solver": "auto"},
        "param_ranges": {
            "alpha": {"min": 0.1, "max": 50.0, "step": 0.1}
        }
    },
    "Prophet": {
        "wrapper": ProphetWrapper(),
        "default_params": {
            "seasonality_mode": "multiplicative", "weekly_seasonality": True,
            "changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0,
            "holidays_prior_scale": 10.0
        },
        "param_ranges": {
            "changepoint_prior_scale": {"min": 0.01, "max": 1.0, "step": 0.01},
            "seasonality_prior_scale": {"min": 1.0, "max": 20.0, "step": 0.5},
            "holidays_prior_scale": {"min": 1.0, "max": 20.0, "step": 0.5}
        }
    }
}