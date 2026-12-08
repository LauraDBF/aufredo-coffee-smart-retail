import numpy as np
import pandas as pd

from src.models.base_model import BaseModel


class LagBaselineModel:
    def __init__(self, feature_name: str):
        self.feature_name = feature_name
        self.feature_names_in_ = None

    def fit(self, X, y):
        if self.feature_name not in X:
            raise ValueError(f"Feature de baseline ausente: {self.feature_name}")
        self.feature_names_in_ = list(X.columns)
        return self

    def predict(self, X):
        if self.feature_name not in X:
            raise ValueError(f"Feature de baseline ausente: {self.feature_name}")
        return np.asarray(X[self.feature_name], dtype=float)


class TrainingMeanModel:
    def __init__(self):
        self.value = None

    def fit(self, y):
        values = np.asarray(y, dtype=float)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("A baseline média exige alvos válidos e não vazios.")
        self.value = float(values.mean())
        return self

    def predict(self, X):
        if self.value is None:
            raise RuntimeError("O baseline ainda não foi treinado.")
        return np.full(len(X), self.value, dtype=float)


class WeekdayMeanModel:
    def __init__(self):
        self.fallback = None
        self.means = None

    def fit(self, X, y):
        if "day_of_week" not in X:
            raise ValueError("Feature de dia da semana ausente.")
        values = np.asarray(y, dtype=float)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("A média por dia da semana exige alvos válidos e não vazios.")
        self.fallback = float(values.mean())
        self.means = pd.DataFrame(
            {"day_of_week": X["day_of_week"].to_numpy(), "target": values}
        ).groupby("day_of_week")["target"].mean()
        return self

    def predict(self, X):
        if self.means is None or self.fallback is None:
            raise RuntimeError("O baseline ainda não foi treinado.")
        return (
            X["day_of_week"]
            .map(self.means)
            .fillna(self.fallback)
            .to_numpy(dtype=float)
        )


class LagBaselineWrapper(BaseModel):
    def __init__(self, feature_name: str):
        self.feature_name = feature_name
        self.model = None

    def train(self, X_train, y_train, params):
        self.model = LagBaselineModel(self.feature_name).fit(X_train, y_train)

    def predict(self, X_test):
        if self.model is None:
            raise RuntimeError("O baseline ainda não foi treinado.")
        return self.model.predict(X_test)


class TrainingMeanWrapper(BaseModel):
    def __init__(self):
        self.model = None

    def train(self, X_train, y_train, params):
        self.model = TrainingMeanModel().fit(y_train)

    def predict(self, X_test):
        if self.model is None:
            raise RuntimeError("O baseline ainda não foi treinado.")
        return self.model.predict(X_test)


class WeekdayMeanWrapper(BaseModel):
    def __init__(self):
        self.model = None

    def train(self, X_train, y_train, params):
        self.model = WeekdayMeanModel().fit(X_train, y_train)

    def predict(self, X_test):
        if self.model is None:
            raise RuntimeError("O baseline ainda não foi treinado.")
        return self.model.predict(X_test)
