# src/models/base_model.py
from abc import ABC, abstractmethod

class BaseModel(ABC):
    """Contrato base que todos os modelos devem seguir."""
    
    @abstractmethod
    def train(self, X_train, y_train, params):
        """Treina o modelo com os dados e parâmetros fornecidos."""
        pass

    @abstractmethod
    def predict(self, X_test):
        """Faz a predição."""
        pass