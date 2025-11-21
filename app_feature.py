import streamlit as st
st.set_page_config(page_title="Rastelli Demand Forecasting PoC", layout="wide")

import pandas as pd
import numpy as np
from datetime import timedelta
import io, joblib, time
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


HAS_LGB = True
try:
    import lightgbm as lgb
except ImportError:
    HAS_LGB = False


@st.cache_data
def load_data(uploaded=None):
    if uploaded is None:
        st.error("No CSV uploaded")
        return None
    df = pd.read_csv(uploaded)
    # Parse date with dayfirst to handle DD-MM-YYYY style
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors='coerce')
    df = df.dropna(subset=["date"])  # drop rows where date parsing failed
    return df


def add_time_features(df):
    d = df.copy()
    d["dayofweek"] = d["date"].dt.weekday
    d["month"] = d["date"].dt.month
    d["day"] = d["date"].dt.day
    return d


def make_lags_and_rolls(df, lags=(1,7,14,28), rolls=(7,14)):
    out = []
    for (sku, region), g in df.groupby(["sku", "region"]):
        g = g.sort_values("date").copy()
        for l in lags:
            g[f"lag_{l}"] = g["demand"].shift(l)
        for r in rolls:
            g[f"roll_mean_{r}"] = g["demand"].shift(1).rolling(window=r, min_periods=1).mean()
        out.append(g)
    res = pd.concat(out).reset_index(drop=True)
    return res


def prepare_features(df):
    df = df.copy()
    df = add_time_features(df)
    df = make_lags_and_rolls(df)
    df = df.dropna().reset_index(drop=True)
    return df


def evaluate_df(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def build_pipeline(model_key="rf"):
    numeric = ["price", "is_promo", "dayofweek", "month", 
               "lag_1", "lag_7", "lag_14", "lag_28",
               "roll_mean_7", "roll_mean_14",
               "weather_temp", "holiday_flag", "store_traffic", "marketing_spend"]
    categorical = ["sku", "region"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    if model_key == "rf":
        model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    elif model_key == "lgb" and HAS_LGB:
        model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=42)
    else:
        raise ValueError("Unsupported model or dependency missing")
    return Pipeline([("pre", pre), ("model", model)])


def iterative_forecast(pipeline, history_df, sku, region, horizon=30):
    history_df = history_df.copy()
    history_df["date"] = pd.to_datetime(history_df["date"], dayfirst=True, errors='coerce')
    history_df = history_df.dropna(subset=["date"])
    seed = history_df.sort_values("date").iloc[-28:].copy().reset_index(drop=True)
    current_date = history_df["date"].max()
    rows = []

    feature_cols = ["price", "is_promo", "dayofweek", "month", 
                    "lag_1", "lag_7", "lag_14", "lag_28",
                    "roll_mean_7", "roll_mean_14",
                    "weather_temp", "holiday_flag", "store_traffic", "marketing_spend",
                    "sku", "region"]

    for h in range(1, horizon + 1):
        next_date = current_date + timedelta(days=1)
        base_price = seed["price"].iloc[-1] if not seed.empty else 5.0
        price = base_price * (1 + 0.01 * np.sin(2 * np.pi * (next_date.timetuple().tm_yday) / 90))
        is_promo = np.random.rand() < 0.08
        dayofweek = next_date.weekday()
        month = next_date.month
        weather_temp = seed["weather_temp"].iloc[-1] if "weather_temp" in seed else 20.0
        holiday_flag = seed["holiday_flag"].iloc[-1] if "holiday_flag" in seed else 0
        store_traffic = seed["store_traffic"].iloc[-1] if "store_traffic" in seed else 100
        marketing_spend = seed["marketing_spend"].iloc[-1] if "marketing_spend" in seed else 0.0
        seed_demands = list(seed["demand"])
        while len(seed_demands) < 28:
            seed_demands.insert(0, np.mean(seed_demands) if seed_demands else 10)

        X = pd.DataFrame([{
            "price": round(price, 2), "is_promo": int(is_promo), "dayofweek": dayofweek, "month": month,
            "lag_1": seed_demands[-1], "lag_7": seed_demands[-7], "lag_14": seed_demands[-14], "lag_28": seed_demands[-28],
            "roll_mean_7": np.mean(seed_demands[-7:]), "roll_mean_14": np.mean(seed_demands[-14:]),
            "weather_temp": weather_temp, "holiday_flag": holiday_flag, "store_traffic": store_traffic, "marketing_spend": marketing_spend,
            "sku": sku, "region": region
        }], columns=feature_cols)

        pred = pipeline.predict(X)[0]
        rows.append({"date": next_date, "sku": sku, "region": region, "price": round(price, 2), "is_promo": int(is_promo), "predicted": float(max(0, pred))})

        seed = pd.concat([seed, pd.DataFrame([{"date": next_date, "demand": pred, "price": price,
                                               "is_promo": int(is_promo), "weather_temp": weather_temp, 
                                               "holiday_flag": holiday_flag, "store_traffic": store_traffic,
                                               "marketing_spend": marketing_spend}])], ignore_index=True)
        current_date = next_date
    return pd.DataFrame(rows)


st.title("🍖 Rastelli Demand Forecasting — PoC")
st.markdown("Upload your dataset CSV and train multiple models, compare, forecast, and download results.")

uploaded = st.file_uploader("Upload CSV (columns: date, sku, region, price, is_promo, demand, weather_temp, holiday_flag, store_traffic, marketing_spend)", type=["csv"])
if uploaded:
    df = load_data(uploaded)
    if df is None:
        st.stop()

    col1, col2 = st.columns([1, 2])
    with col1:
        st.header("Modeling choices")
        test_days = st.number_input("Test window (days)", min_value=14, max_value=365, value=90, step=14)
        chosen_models = st.multiselect("Select models", options=["RandomForest", "LightGBM"], default=["RandomForest"])
        forecast_horizon = st.number_input("Forecast horizon (days)", min_value=7, max_value=180, value=30)
        run_train = st.button("Train & Evaluate")

    with col2:
        result_container = st.empty()

    if run_train:
        t0 = time.time()
        df_prep = prepare_features(df)
        last_date = df_prep["date"].max()
        test_start = last_date - pd.Timedelta(days=int(test_days) - 1)
        train_df = df_prep[df_prep["date"] < test_start].copy()
        test_df = df_prep[df_prep["date"] >= test_start].copy()

        if train_df.empty or test_df.empty:
            st.error("Train or test data empty; adjust test window or dataset.")
            st.stop()

        results = {}
        artifacts = {}

        # Train models
        for model_name in chosen_models:
            key = "rf" if model_name == "RandomForest" else "lgb"
            if key == "lgb" and not HAS_LGB:
                st.warning(f"{model_name} not installed; skipping.")
                continue
            with st.spinner(f"Training {model_name}..."):
                pipeline = build_pipeline(key)
                feature_cols = ["price", "is_promo", "dayofweek", "month", 
                                "lag_1", "lag_7", "lag_14", "lag_28",
                                "roll_mean_7", "roll_mean_14",
                                "weather_temp", "holiday_flag", "store_traffic", "marketing_spend",
                                "sku", "region"]
                X_train = train_df[feature_cols]
                y_train = train_df["demand"]
                X_test = test_df[feature_cols]
                y_test = test_df["demand"]
                pipeline.fit(X_train, y_train)
                preds = pipeline.predict(X_test)
                metrics = evaluate_df(y_test, preds)
                results[model_name] = metrics
                artifacts[model_name] = pipeline
                st.success(f"{model_name} trained — MAE: {metrics['MAE']:.2f}")

        leaderboard = pd.DataFrame.from_dict(results, orient="index").reset_index().rename(columns={"index": "model"})
        leaderboard = leaderboard.sort_values("MAE")
        result_container.subheader("Model comparison")
        result_container.dataframe(leaderboard)

        best_model = leaderboard.iloc[0]["model"]
        best_pipeline = artifacts[best_model]
        st.markdown(f"**Best model:** {best_model}")

        # Forecast generation per SKU-region
        futures = []
        for (sku, region), group_df in df.groupby(["sku", "region"]):
            group_df["date"] = pd.to_datetime(group_df["date"], dayfirst=True, errors='coerce')
            fc_df = iterative_forecast(best_pipeline, group_df, sku, region, horizon=forecast_horizon)
            futures.append(fc_df)
        forecast_df = pd.concat(futures).reset_index(drop=True)

        st.subheader(f"{forecast_horizon}-day Forecast")
        st.dataframe(forecast_df.head(200))

        agg_fc = forecast_df.groupby("date")["predicted"].sum().reset_index()
        fig_fc = px.line(agg_fc, x="date", y="predicted", title=f"Aggregated {forecast_horizon}-day Forecast")
        st.plotly_chart(fig_fc, width='stretch')

        # Download buttons
        model_path = "best_model_joblib.pkl"
        joblib.dump(best_pipeline, model_path)
        with open(model_path, "rb") as f:
            st.download_button("Download best model (joblib)", f, file_name="rastelli_best_model.pkl")

        csv_buf = io.StringIO()
        forecast_df.to_csv(csv_buf, index=False)
        st.download_button("Download forecast CSV", csv_buf.getvalue(), file_name=f"rastelli_forecast_{forecast_horizon}d.csv")

else:
    st.info("Please upload a dataset CSV to start the forecasting PoC.")
