import lightgbm as lgb
from src.models.base_model import BaseModel

class LightGBMWrapper(BaseModel):
    def __init__(self):
        self.model = None

    def train(self, X_train, y_train, params):
        params = dict(params)
        params['verbose'] = -1
        params.setdefault('random_state', 42)
        params.setdefault('n_jobs', -1)
        self.model = lgb.LGBMRegressor(**params)
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)