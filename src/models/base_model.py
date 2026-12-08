# src/models/base_model.py
from abc import ABC, abstractmethod

class BaseModel(ABC):
    """
    Contrato base que todos os modelos devem seguir.
    Define os métodos que serão chamados pelo orquestrador (model_trainer.py).
    """
    
    @abstractmethod
    def train(self, X_train, y_train, params):
        """
        Treina o modelo com os dados e parâmetros fornecidos.
        
        :param X_train: DataFrame com as features de treino.
        :param y_train: Series com a variável alvo (y) de treino.
        :param params: Dicionário com os hiperparâmetros escolhidos na UI.
        """
        pass

    @abstractmethod
    def predict(self, X_test):
        """
        Faz a predição usando o modelo treinado.
        
        :param X_test: DataFrame com as features de teste.
        :return: Array/Lista com as previsões.
        """
        pass