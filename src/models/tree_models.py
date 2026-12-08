import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from src.models.base_model import BaseModel

class TreeModelWrapper(BaseModel):
    def __init__(self, model_type):
        self.model_type = model_type
        self.model = None

    def train(self, X_train, y_train, params):
        params = dict(params)
        if self.model_type == 'xgboost':
            params.setdefault('random_state', 42)
            params.setdefault('n_jobs', -1)
            self.model = xgb.XGBRegressor(**params)
        elif self.model_type == 'random_forest':
            params.setdefault('random_state', 42)
            params.setdefault('n_jobs', -1)
            self.model = RandomForestRegressor(**params)
        elif self.model_type == 'gradient_boosting':
            params.setdefault('random_state', 42)
            self.model = GradientBoostingRegressor(**params)
        else:
            raise ValueError(f"Tipo de modelo de árvore não suportado: {self.model_type}")

        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)