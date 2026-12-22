# Gold Price Prediction

Predicts the gold price (USD per ounce) from silver price, oil price, USD-INR rate,
S&P 500 index and inflation rate. Compares Linear Regression and Random Forest and
uses the one with the higher R2 score.

Note: the data is synthetic, not real market data. Do not use it for investment.

## Run on Windows
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
