from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from src.models.base_model import BaseModel

class LinearModelWrapper(BaseModel):
    def __init__(self, model_type):
        self.model_type = model_type
        self.model = None

    def train(self, X_train, y_train, params):
        params = dict(params)
        if self.model_type == 'linear':
            self.model = make_pipeline(StandardScaler(), LinearRegression(**params))
        elif self.model_type == 'ridge':
            self.model = make_pipeline(StandardScaler(), Ridge(**params))
        elif self.model_type == 'elasticnet':
            params.setdefault('random_state', 42)
            self.model = make_pipeline(StandardScaler(), ElasticNet(**params))
        else:
            raise ValueError(f"Tipo de modelo linear não suportado: {self.model_type}")

        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)