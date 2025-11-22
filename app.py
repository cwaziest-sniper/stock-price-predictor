import pandas as pd
import streamlit as st

from config import DataConfig, FeatureConfig, ModelConfig
from data.data_loader import DataLoader
from data.feature_engineer import FeatureEngineer
from evaluation.evaluator import Evaluator
from models.regression_model import RandomForestStockModel

st.set_page_config(page_title="Stock Price Predictor", layout="wide")

st.title("Stock Price Predictor")
st.write(
    "Predict next-day closing prices using a Random Forest model trained on "
    "technical indicators from Yahoo Finance data."
)

# SIDEBAR CONTROLS
st.sidebar.header("Settings")

ticker=st.sidebar.text_input("Ticker", value="AAPL")
period= st.sidebar.selectbox("History period", ["1mo","3mo","6mo","1y",
                                                "3y","5y"
                                                ], index=3)
interval= st.sidebar.selectbox("Interval", ["1d", "1h", "1wk"], index=0)

load_btn= st.sidebar.button("Load Data")
train_btn= st.sidebar.button("Train model")
predict_btn= st.sidebar.button("Predict next close")

# initiazlize session_state keys
for key in ("df", "feature_engineer", "model","X_test","y_test","y_pred"):
    if key not in st.session_state:
        st.session_state[key]= None

if load_btn:
    try:
        data_config= DataConfig(ticker=ticker,period=period,interval=interval)
        loader=DataLoader(data_config)

        with st.spinner(f"DOwnloading {ticker} data.."):
            df= loader.load_data()
        
        st.session_state["df"]= df

        st.success(f"Loaded {len(df)} rows for {ticker}.")
        st.subheader(f"{ticker} - Historical Close Prices")
        st.line_chart(df["Close"])


    except Exception as exc:
        st.error(f"Error while loading data: {exc}")

# ---- TRAIN MODEL----
if train_btn:
    df= st.session_state.get("df")
    if df is None:
        st.error("Pleae load data first.")
    else:
        data_config= DataConfig(ticker=ticker,period=period,interval=interval)
        feature_config= FeatureConfig()
        fe= FeatureEngineer(data_config,feature_config)

        with st.spinner("Building features and training model..."):
            X_train,X_test,y_train,y_test=fe.build_features(df)

            model_config= ModelConfig()
            model= RandomForestStockModel(model_config)
            model.fit(X_train,y_train)

            evaluator= Evaluator()
            y_pred= model.predict(X_test)
            result=evaluator.evaluate(y_test,y_pred)

        # save to session
        st.session_state["feature_engineer"] = fe
        st.session_state["model"] = model
        st.session_state["X_test"] = X_test
        st.session_state["y_test"] = y_test
        st.session_state["y_pred"] = y_pred

        st.success("Model trained successfully!")

        st.subheader(" MODEL PERFORMANCE")
        col1,col2,col3= st.columns(3)
        col1.metric("RMSE", f"{result.rmse:.4f}")
        col2.metric("MAE", f"{result.mae:.4f}")
        col3.metric("R²", f"{result.r2:.4f}")

        st.subheader("Actual vs Predicted (Test set)")
        chart_df= pd.DataFrame({"Actual": y_test.values, "Predicted":y_pred},
                               index=y_test.index)
        
        st.line_chart(chart_df)

if predict_btn:
    model= st.session_state.get("model")
    fe: FeatureEngineer | None= st.session_state.get("feature_engineer")
    df=st.session_state.get("df")

    if model is None or fe is None or df is None:
        st.error("Please load data and train the model first.")
    else:
        with st.spinner("Generating next-day prediction..."):
            #rebuild feature frame for full data
            feat_df= fe.add_technical_indicators(df)
            feat_df= fe.create_target(feat_df)

            feature_cols= fe.get_feature_columns()
            X_full= feat_df[feature_cols]

            last_row=X_full.iloc[[-1]]
            next_price= model.predict(last_row)[0]

        st.subheader("Next-day prediction")
        st.metric("Predicted next close", f"${next_price:.2f}")
