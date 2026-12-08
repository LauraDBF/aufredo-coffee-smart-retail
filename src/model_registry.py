# src/model_registry.py
from src.models.linear_models import LinearModelWrapper
from src.models.tree_models import TreeModelWrapper
from src.models.prophet_model import ProphetWrapper
from src.models.lightgbm_model import LightGBMWrapper
from src.models.baseline_models import (
    LagBaselineWrapper,
    TrainingMeanWrapper,
    WeekdayMeanWrapper,
)

MODELOS_DISPONIVEIS = {
    "Naive (dia anterior)": {
        "wrapper": LagBaselineWrapper("lag_1"),
        "default_params": {},
        "param_ranges": {},
    },
    "Média do treino": {
        "wrapper": TrainingMeanWrapper(),
        "default_params": {},
        "param_ranges": {},
    },
    "Média por dia da semana": {
        "wrapper": WeekdayMeanWrapper(),
        "default_params": {},
        "param_ranges": {},
    },
    "Naive sazonal (7 dias)": {
        "wrapper": LagBaselineWrapper("lag_7"),
        "default_params": {},
        "param_ranges": {},
    },
    "XGBoost": {
        "wrapper": TreeModelWrapper('xgboost'),
        "default_params": {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 1, "gamma": 0.0, "random_state": 42,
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
            "reg_lambda": {"min": 0.0, "max": 10.0, "step": 0.1},
            "random_state": {"min": 0, "max": 1000, "step": 1}
        },
        "param_options": {"n_jobs": [-1, 1, 2, 4, 8]},
    },
    "LightGBM": {
        "wrapper": LightGBMWrapper(),
        "default_params": {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_samples": 20, "num_leaves": 31, "subsample_freq": 1,
            "reg_alpha": 0.0, "reg_lambda": 1.0, "random_state": 42
        },
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01},
            "subsample": {"min": 0.5, "max": 1.0, "step": 0.1},
            "colsample_bytree": {"min": 0.5, "max": 1.0, "step": 0.1},
            "min_child_samples": {"min": 5, "max": 50, "step": 5}, # NOVO
            "num_leaves": {"min": 8, "max": 128, "step": 4},
            "subsample_freq": {"min": 0, "max": 5, "step": 1},
            "reg_alpha": {"min": 0.0, "max": 10.0, "step": 0.1},
            "reg_lambda": {"min": 0.0, "max": 10.0, "step": 0.1},
            "random_state": {"min": 0, "max": 1000, "step": 1}
        },
        "param_options": {"n_jobs": [-1, 1, 2, 4, 8]},
    },
    "Gradient Boosting": {
        "wrapper": TreeModelWrapper('gradient_boosting'),
        "default_params": {
            "n_estimators": 200, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 1.0, "min_samples_split": 2, "min_samples_leaf": 1,
            "max_features": None, "random_state": 42
        },
        "param_ranges": {
            "n_estimators": {"min": 50, "max": 1000, "step": 50},
            "max_depth": {"min": 3, "max": 20, "step": 1},
            "learning_rate": {"min": 0.01, "max": 0.3, "step": 0.01},
            "subsample": {"min": 0.5, "max": 1.0, "step": 0.1},
            "min_samples_split": {"min": 2, "max": 20, "step": 1},
            "min_samples_leaf": {"min": 1, "max": 10, "step": 1},
            "random_state": {"min": 0, "max": 1000, "step": 1}
        },
        "param_options": {"max_features": [None, "sqrt", "log2"]},
    },
    "Random Forest": {
        "wrapper": TreeModelWrapper('random_forest'),
        "default_params": {
            "n_estimators": 300, "max_depth": 10,
            "min_samples_split": 2, "min_samples_leaf": 1,
            "max_features": "sqrt", "bootstrap": True, "random_state": 42
        },
        "param_ranges": {
            "n_estimators": {"min": 100, "max": 2000, "step": 50},
            "max_depth": {"min": 3, "max": 30, "step": 1},
            "min_samples_split": {"min": 2, "max": 20, "step": 1},
            "min_samples_leaf": {"min": 1, "max": 10, "step": 1},
            "random_state": {"min": 0, "max": 1000, "step": 1}
        },
        "param_options": {
            "max_features": ["sqrt", "log2", 1.0],
            "bootstrap": [True, False],
            "n_jobs": [-1, 1, 2, 4, 8],
        },
    },
    "Regressão Linear": {
        "wrapper": LinearModelWrapper('linear'),
        "default_params": {"fit_intercept": True},
        "param_ranges": {},
        "param_options": {"fit_intercept": [True, False]},
    },
    "ElasticNet (Linear)": {
        "wrapper": LinearModelWrapper('elasticnet'),
        "default_params": {
            "alpha": 100.0, "l1_ratio": 0.1, "max_iter": 5000, "tol": 1e-4,
            "fit_intercept": True, "selection": "cyclic", "random_state": 42
        },
        "param_ranges": {
            "alpha": {"min": 0.01, "max": 200.0, "step": 1.0},
            "l1_ratio": {"min": 0.01, "max": 1.0, "step": 0.01},
            "max_iter": {"min": 500, "max": 10000, "step": 500},
            "tol": {"min": 0.00001, "max": 0.01, "step": 0.00001}
        },
        "param_options": {
            "fit_intercept": [True, False],
            "selection": ["cyclic", "random"],
        },
    },
    "Ridge (L2)": {
        "wrapper": LinearModelWrapper('ridge'),
        "default_params": {"alpha": 1.0, "solver": "auto", "fit_intercept": True},
        "param_ranges": {
            "alpha": {"min": 0.1, "max": 50.0, "step": 0.1}
        },
        "param_options": {
            "solver": ["auto", "svd", "lsqr"],
            "fit_intercept": [True, False],
        },
    },
    "Prophet": {
        "wrapper": ProphetWrapper(),
        "default_params": {
            "seasonality_mode": "multiplicative", "weekly_seasonality": True,
            "changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0
        },
        "param_ranges": {
            "changepoint_prior_scale": {"min": 0.01, "max": 1.0, "step": 0.01},
            "seasonality_prior_scale": {"min": 1.0, "max": 20.0, "step": 0.5},
        },
        "param_options": {
            "seasonality_mode": ["additive", "multiplicative"],
            "weekly_seasonality": [True, False],
        },
    }
}