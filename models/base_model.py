from abc import ABC, abstractmethod
from typing import Any

class BaseModel(ABC):
    """Abstract base class for ML models"""

    @abstractmethod
    def fit(self,x,y)-> None:
        """"Train the model"""
        raise NotImplementedError
    
    @abstractmethod
    def predict(self,X) -> Any :
        """Generate predictions"""
        raise NotImplementedError
    
    @abstractmethod
    def get_name(self)-> str:
        """Human-friendly model name."""
        raise NotImplementedError