from sklearn.ensemble import RandomForestRegressor

from config import ModelConfig
from models.base_model import BaseModel

class RandomForestStockModel(BaseModel):
    """Random Forest regressor wrapper for stock prediction"""

    def __init__(self, config: ModelConfig):
        self.config= config
        self.model= RandomForestRegressor(
            n_estimators=config.n_estimators,
            random_state=config.random_state,
            n_jobs=config.n_jobs,
            max_depth=config.max_depth
        )
    def fit(self,X,y)-> None:
        self.model.fit(X,y)

    def predict(self,X):
        return self.model.predict(X)
    
    def get_name(self)-> str:
        return "RandomForestRegressor"