Stock Price Predictor

A Streamlit web application that predicts next-day stock closing prices

    -using a Random Forest Regression model trained on historical technical indicators from Yahoo Finance.

This project is fully containerized with Docker, making it easy to run on any system without installing Python or dependencies.


---Features---

    -Fetches historical stock data from Yahoo Finance

    -Generates technical indicators (SMA, EMA, RSI, MACD, etc.)

    -Trains a Random Forest machine learning model

    -Predicts next-day closing price

    -Interactive Streamlit interface

    -100% portable using Docker

------ STEPS TO RUN (MUST HAVE DOCKER INSTALLED) ------

1. Clone the github repository

2. Build the Docker image

    docker build -t stock_app .

3. Run the Docker container

    docker run -p 8501:8501 stock_app

    You can now view your Streamlit app in your browser.
    Network URL: http://0.0.0.0:8501
    External URL: http://localhost:8501

4. Head over to this local URL in your browser

    http://localhost:8501

5. TO STOP THE PROGRAM

    either:
        - kill the terminal
        or
        - docker stop <container-id>

        You can find container id in the docker desktop app or you can run in the terminal:
            docker ps

WITHOUT DOCKER YOU MUST HAVE ALL REQUIREMENTS INSTALLED . CLONE THE REPO THEN RUN:
    streamlit run app.py

    
