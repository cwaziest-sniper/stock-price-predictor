from config import DataConfig, FeatureConfig, ModelConfig
from data.data_loader import DataLoader
from data.feature_engineer import FeatureEngineer
from evaluation.evaluator import Evaluator
from models.regression_model import RandomForestStockModel

def run_pipeline(ticker: str="AAPL") ->None:
    print("\n=== STOCK PREDICTOR PIPELINE ===\n")
    print(f"Ticker: {ticker}")

    #1. LOAD data
    data_config=DataConfig(ticker=ticker)
    loader=DataLoader(data_config)
    df= loader.load_data()
    print(f"Downloaded {len(df)} rows of data.")
    print("\n--- DEBUG RAW DATA ---")
    print("df.columns:", df.columns)
    print(df.head())
    print(df.tail())


    #2. BUILD features
    feature_config=FeatureConfig()
    fe= FeatureEngineer(data_config, feature_config)
    X_train, X_test, y_train, y_test= fe.build_features(df)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    #3 TRAIN model
    model_config=ModelConfig()
    model= RandomForestStockModel(model_config)
    model.fit(X_train, y_train)

    #4 EVALUATE model
    evaluator= Evaluator()
    y_pred= model.predict(X_test)
    result= evaluator.evaluate(y_test,y_pred)

    print("\n=== Evaluation ===")
    print(f"RMSE: {result.rmse:.4f}")
    print(f"MAE : {result.mae:.4f}")
    print(f"R²  : {result.r2:.4f}\n")

if __name__=="__main__":
    run_pipeline()
