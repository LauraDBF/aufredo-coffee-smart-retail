from prophet import Prophet
from src.models.base_model import BaseModel

class ProphetWrapper(BaseModel):
    def __init__(self):
        self.model = None

    def train(self, X_train, y_train, params):
        # O Prophet não aceita X_train, precisa do formato ds/y
        import pandas as pd
        df_train = pd.DataFrame({'ds': X_train['date'], 'y': y_train})
        self.model = Prophet(**params)
        self.model.fit(df_train)

    def predict(self, X_test):
        import pandas as pd
        df_test = pd.DataFrame({'ds': X_test['date']})
        forecast = self.model.predict(df_test)
        return forecast['yhat'].values