from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error, r2_score

@dataclass
class EvaluationResult:
    rmse:float #root mean squared error
    mae:float  # mean absolute error
    r2:float   # coefficient of determination

class Evaluator:
    """Computes regression metrics and plots results"""
    def evaluate(self, y_true, y_pred) -> EvaluationResult:
       y_true= np.asarray(y_true)
       y_pred=np.asarray(y_pred)

       mse=mean_squared_error(y_true,y_pred)
       rmse=np.sqrt(mse) #root mse
       mae= mean_absolute_error(y_true,y_pred)
       r2=r2_score(y_true,y_pred)

       return EvaluationResult(rmse=rmse,mae=mae,r2=r2)

        