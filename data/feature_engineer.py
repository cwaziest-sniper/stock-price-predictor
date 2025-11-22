import pandas as pd


from config import DataConfig, FeatureConfig

class FeatureEngineer:
    """
    Builds ML- ready features from raw OHLCV data.

    features:
       - 1 day return
       - 3 moving averages
       - 10 day volatility
    Target:
       -next-day closing price
    """

    def __init__(self,data_config: DataConfig, feature_config: FeatureConfig):
        self.data_config= data_config
        self.feature_config= feature_config
        
        #---internal helpers---
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Keep only Close column for safety
        target = self.data_config.target_column
        df[target] = pd.to_numeric(df[target], errors="coerce")

        # Drop rows where Close is missing
        df = df.dropna(subset=[target])

        # --- Indicators ---
        # Returns
        df["return_1d"] = df[target].pct_change()

        # Moving averages
        df[f"sma_{self.feature_config.window_short}"] = (
            df[target].rolling(self.feature_config.window_short).mean()
        )
        df[f"sma_{self.feature_config.window_medium}"] = (
            df[target].rolling(self.feature_config.window_medium).mean()
        )
        df[f"sma_{self.feature_config.window_long}"] = (
            df[target].rolling(self.feature_config.window_long).mean()
        )

        # Volatility
        df["volatility_10"] = df["return_1d"].rolling(10).std()

        return df

        
    def create_target(self, df:pd.DataFrame)-> pd.DataFrame:
        """Add 'target' column = future close price"""
        df = df.copy()
        df["target"] = df[self.data_config.target_column].shift(-1)
        return df
    
    def build_features(self, df: pd.DataFrame):
        print("\n--- DEBUG FEATURE ENGINEERING ---")

        print("Initial df size:", len(df))

        # Build raw features + target
        df = self.add_technical_indicators(df)
        print("After indicators:", len(df))

        df = self.create_target(df)
        print("After target shift:", len(df))
        
        # Feature columns
        feature_cols = [
            "return_1d",
            f"sma_{self.feature_config.window_short}",
            f"sma_{self.feature_config.window_medium}",
            f"sma_{self.feature_config.window_long}",
            "volatility_10",
        ]

        # Keep only columns used for ML
        df = df[feature_cols + ["target"]]
        print("After column selection:", len(df))

        # Convert only ML columns to numeric
        for col in feature_cols + ["target"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        print("After numeric conversion:", len(df))

        # Drop rows that have NaN anywhere in ML columns
        df = df.dropna(subset=feature_cols + ["target"]).copy()

        print("After dropna:", len(df))

        if len(df) < 10:
            print("FINAL SIZE TOO SMALL:", len(df))
            raise ValueError("Not enough valid data after feature engineering.")

        split_index = int(len(df) * (1 - self.feature_config.test_size))

        X_train = df.iloc[:split_index][feature_cols]
        y_train = df.iloc[:split_index]["target"]

        X_test = df.iloc[split_index:][feature_cols]
        y_test = df.iloc[split_index:]["target"]

        print("Train:", len(X_train), "Test:", len(X_test))
        print("--- END DEBUG ---\n")

        return X_train, X_test, y_train, y_test

    
    def get_feature_columns(self)-> list[str]:
        """Return the order of feature columns used for training."""
        return [
            "return_1d",
            f"sma_{self.feature_config.window_short}",
            f"sma_{self.feature_config.window_medium}",
            f"sma_{self.feature_config.window_long}",
            "volatility_10"
        ]
        
