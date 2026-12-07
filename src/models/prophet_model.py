# src/models/prophet_model.py
from prophet import Prophet
from src.models.base_model import BaseModel

class ProphetWrapper(BaseModel):
    def __init__(self):
        self.model = None

    def train(self, X_train, y_train, params):
        # O Prophet espera um DataFrame com 'ds' e 'y'
        # Como o model_trainer já passou no formato correto, basta usar
        self.model = Prophet(**params)
        self.model.fit(X_train) # X_train já é o train_prophet (ds, y)

    def predict(self, X_test):
        # X_test já é o test_prophet (ds)
        forecast = self.model.predict(X_test)
        return forecast['yhat'].values