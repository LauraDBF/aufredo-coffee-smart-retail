# src/model_registry.py
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from prophet import Prophet

MODELOS_DISPONIVEIS = {
    "XGBoost": {
        "class": xgb.XGBRegressor,
        "type": "tree",
        "default_params": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 500, "step": 50},
            "max_depth": {"min": 3, "max": 12, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01}
        }
    },
    "Gradient Boosting": {
        "class": GradientBoostingRegressor,
        "type": "tree",
        "default_params": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 300, "step": 50},
            "max_depth": {"min": 3, "max": 10, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01}
        }
    },
    "Random Forest": {
        "class": RandomForestRegressor,
        "type": "tree",
        "default_params": {"n_estimators": 100, "max_depth": 10},
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 300, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1}
        }
    },
    "Regressão Linear": {
        "class": LinearRegression,
        "type": "linear",
        "default_params": {},
        "param_ranges": {}
    },
    "Ridge (L2)": {
        "class": Ridge,
        "type": "linear",
        "default_params": {"alpha": 1.0},
        "param_ranges": {
            "alpha": {"min": 0.1, "max": 10.0, "step": 0.1}
        }
    },
    "Prophet": {
        "class": Prophet,
        "type": "time_series",
        "default_params": {"seasonality_mode": "multiplicative", "weekly_seasonality": True},
        "param_ranges": {}
    }
}