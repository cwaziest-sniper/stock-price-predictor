from dataclasses import dataclass

@dataclass
class DataConfig:
    """Configuration for downloading market data"""
    ticker: str="AAPL"
    period: str= "1y"
    interval: str= "1d"  # could be 1d 1h 1wk
    target_column: str= "Close"
    prediction_horizon: int=1 # predict next-day close


@dataclass
class FeatureConfig:
    """Configuration for feature engineering"""
    window_short: int=5
    window_medium: int=10
    window_long: int= 20
    test_size: float=0.2  #20% test split

@dataclass
class ModelConfig:
    """Configuration for prediction model"""
    n_estimators: int=200
    random_state: int=42
    n_jobs: int | None=-1
    max_depth: int | None = None