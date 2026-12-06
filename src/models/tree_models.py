import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from src.models.base_model import BaseModel

class TreeModelWrapper(BaseModel):
    def __init__(self, model_type):
        self.model_type = model_type
        self.model = None

    def train(self, X_train, y_train, params):
        # O X_train já chega limpo, sem a coluna 'date'
        if self.model_type == 'xgboost':
            self.model = xgb.XGBRegressor(**params)
        elif self.model_type == 'random_forest':
            self.model = RandomForestRegressor(**params)
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(**params)
            
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)