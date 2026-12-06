from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from src.models.base_model import BaseModel

class LinearModelWrapper(BaseModel):
    def __init__(self, model_type):
        self.model_type = model_type
        self.model = None

    def train(self, X_train, y_train, params):
        # O X_train já chega limpo, sem a coluna 'date'
        if self.model_type == 'linear':
            self.model = LinearRegression(**params)
        elif self.model_type == 'ridge':
            self.model = Ridge(**params)
        elif self.model_type == 'elasticnet':
            self.model = ElasticNet(**params)
            
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)