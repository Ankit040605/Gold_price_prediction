"""Gold price prediction using synthetic market data."""
import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

CSV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Gold_data.csv")


def create_data(n=1000, seed=42):
    """Make synthetic (fake) market records. Same seed = same data."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "silver_price": rng.uniform(18, 90, n).round(2),    # USD per ounce
        "oil_price": rng.uniform(50, 120, n).round(2),      # USD per barrel
        "usd_inr": rng.uniform(70, 100, n).round(2),        # rupees per dollar
        "sp500": rng.uniform(3000, 8000, n).round(0),       # US stock index
        "inflation_rate": rng.uniform(1, 10, n).round(1),   # percent
    })
    # Gold price depends on the inputs, plus random noise
    price = (300 + 35 * df["silver_price"] + 3 * df["oil_price"]
             + 8 * df["usd_inr"] + 0.15 * df["sp500"]
             + 60 * df["inflation_rate"] + rng.normal(0, 120, n))
    df["gold_price"] = price.round(2)  # USD per ounce
    df.to_csv(CSV_FILE, index=False)


@st.cache_resource  # train only once, not on every slider move
def train_models():
    if not os.path.exists(CSV_FILE):
        create_data()
    df = pd.read_csv(CSV_FILE)
    X = df.drop(columns="gold_price")  # inputs
    y = df["gold_price"]               # output (target)
    # 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results.append({"Model": name,
                        "R2 score": round(r2_score(y_test, pred), 3),
                        "MAE": round(mean_absolute_error(y_test, pred), 2)})
    table = pd.DataFrame(results)
    best = table.loc[table["R2 score"].idxmax(), "Model"]  # higher R2 wins
    return models[best], best, table


model, best_name, table = train_models()

st.title("Gold Price Prediction")
st.write("Set the market values, then click **Predict price**.")

inputs = {
    "silver_price": st.slider("Silver price (USD/ounce)", 18.0, 90.0, 40.0, 0.5),
    "oil_price": st.slider("Oil price (USD/barrel)", 50.0, 120.0, 80.0, 0.5),
    "usd_inr": st.slider("USD to INR rate", 70.0, 100.0, 85.0, 0.5),
    "sp500": st.slider("S&P 500 index", 3000, 8000, 5500, 50),
    "inflation_rate": st.slider("Inflation rate (%)", 1.0, 10.0, 4.0, 0.1),
}

if st.button("Predict price"):
    price = float(model.predict(pd.DataFrame([inputs]))[0])
    st.subheader(f"Predicted gold price: ${price:,.2f} per ounce")

st.subheader("Model comparison")
st.table(table)
st.caption(f"Model used for prediction: {best_name}. Data is synthetic.")
