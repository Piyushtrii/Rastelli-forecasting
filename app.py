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

# Optional dependencies
HAS_LGB = True
HAS_XGB = True
try:
    import lightgbm as lgb  # noqa: F401
except Exception:
    HAS_LGB = False
try:
    import xgboost as xgb  # noqa: F401
except Exception:
    HAS_XGB = False

@st.cache_data
def generate_synthetic(start_date="2023-01-01", end_date="2024-12-31"):
    np.random.seed(42)
    dates = pd.date_range(start_date, end_date, freq="D")
    skus = ["Beef_Ribeye", "Chicken_Breast", "Salmon_Fillet"]
    regions = ["North", "South"]
    rows = []
    for sku in skus:
        for region in regions:
            base = {"Beef_Ribeye": 80, "Chicken_Breast": 200, "Salmon_Fillet": 60}[sku]
            region_factor = 1.0 if region == "North" else 0.9
            seasonal_amp = {"Beef_Ribeye": 30, "Chicken_Breast": 50, "Salmon_Fillet": 20}[sku]
            for d in dates:
                day_of_year = d.timetuple().tm_yday
                yearly = seasonal_amp * np.sin(2 * np.pi * day_of_year / 365.25)
                weekday = d.weekday()
                weekly = 1.15 if weekday >= 5 else 1.0
                is_promo = np.random.rand() < 0.08
                promo_boost = 1.5 if is_promo else 1.0
                base_price = {"Beef_Ribeye": 12.0, "Chicken_Breast": 5.0, "Salmon_Fillet": 10.0}[sku]
                price = base_price * (1 + 0.02 * np.sin(2 * np.pi * day_of_year / 90) + np.random.normal(0, 0.01))
                noise = np.random.normal(0, 8)
                demand = max(0, (base * region_factor * weekly * promo_boost + yearly) * (100 / (100 + (price - base_price) * 5)) + noise)
                rows.append({
                    "date": d,
                    "sku": sku,
                    "region": region,
                    "price": round(price, 2),
                    "is_promo": int(is_promo),
                    "demand": float(round(demand, 0))
                })
    df = pd.DataFrame(rows)
    df.sort_values(["sku", "region", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def add_time_features(df):
    d = df.copy()
    d["dayofweek"] = d["date"].dt.weekday
    d["month"] = d["date"].dt.month
    d["day"] = d["date"].dt.day
    return d

def make_lags_and_rolls(df, lags=(1,7,14,28), rolls=(7,14)):
    out = []
    for (sku, region), g in df.groupby(["sku","region"]):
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
    df["date"] = pd.to_datetime(df["date"], errors="coerce")  # <--- Add this
    df = add_time_features(df)
    df = make_lags_and_rolls(df)
    df = df.dropna().reset_index(drop=True)
    return df


def evaluate_df(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

def build_pipeline(model_key="rf"):
    numeric = ["price","is_promo","dayofweek","month","lag_1","lag_7","lag_14","lag_28","roll_mean_7","roll_mean_14"]
    categorical = ["sku","region"]
    pre = ColumnTransformer([("num", StandardScaler(), numeric),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    if model_key == "rf":
        model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
        return Pipeline([("pre", pre), ("model", model)])
    if model_key == "lgb" and HAS_LGB:
        model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=42)
        return Pipeline([("pre", pre), ("model", model)])
    if model_key == "xgb" and HAS_XGB:
        model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=-1)
        return Pipeline([("pre", pre), ("model", model)])
    raise ValueError("Unsupported model or dependency missing")

def iterative_forecast(pipeline, history_df, sku, region, horizon=30):
    # Ensure 'date' column is datetime type
    history_df = history_df.copy()
    history_df["date"] = pd.to_datetime(history_df["date"], dayfirst=True, errors='coerce') 

    # Get last date as datetime
    current_date = history_df["date"].max()  

    # Seed initialization
    seed = history_df.sort_values("date").iloc[-28:].copy().reset_index(drop=True)
    rows = []

    for h in range(1, horizon+1):
        next_date = current_date + timedelta(days=1)
        base_price = {"Beef_Ribeye": 12.0, "Chicken_Breast": 5.0, "Salmon_Fillet": 10.0}.get(sku, 5.0)
        price = base_price * (1 + 0.01 * np.sin(2*np.pi*(next_date.timetuple().tm_yday)/90))
        is_promo = np.random.rand() < 0.08
        dayofweek = next_date.weekday()
        month = next_date.month
        seed_demands = list(seed["demand"])
        while len(seed_demands) < 28:
            seed_demands.insert(0, np.mean(seed_demands) if seed_demands else 10)
        X = pd.DataFrame([{
            "price": round(price,2), "is_promo": int(is_promo), "dayofweek": dayofweek, "month": month,
            "lag_1": seed_demands[-1], "lag_7": seed_demands[-7], "lag_14": seed_demands[-14], "lag_28": seed_demands[-28],
            "roll_mean_7": np.mean(seed_demands[-7:]), "roll_mean_14": np.mean(seed_demands[-14:]),
            "sku": sku, "region": region
        }])
        pred = pipeline.predict(X)[0]
        rows.append({"date": next_date, "sku": sku, "region": region, "price": round(price,2), "is_promo": int(is_promo), "predicted": float(max(0, pred))})
        seed = pd.concat([seed, pd.DataFrame([{"date": next_date, "demand": pred}])], ignore_index=True)
        current_date = next_date
    return pd.DataFrame(rows)

st.title("🍖 Rastelli Demand Forecasting — PoC")
st.markdown("Generate synthetic data or upload your own CSV. Train multiple models, compare, forecast, and download artifacts.")

col1, col2 = st.columns([1, 2])
with col1:
    st.header("1) Data")
    data_mode = st.radio("Data source:", ("Synthetic sample data", "Upload CSV"), index=0)
    if data_mode == "Synthetic sample data":
        df = generate_synthetic()
        st.success("Synthetic dataset generated (3 SKUs × 2 regions, 2023-01-01 -> 2024-12-31)")
        if st.checkbox("Show sample rows", value=False):
            st.dataframe(df.head(200))
    else:
        uploaded = st.file_uploader("Upload CSV (columns: date, sku, region, price, is_promo, demand)", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded, parse_dates=["date"])
            st.success("Uploaded dataset loaded")
            if st.checkbox("Show uploaded sample", value=False):
                st.dataframe(df.head(200))
        else:
            st.info("Upload a CSV or choose Synthetic data.")
            st.stop()

    st.markdown("---")
    st.header("2) Modeling choices")
    test_days = st.number_input("Test window (days, last N days used for test)", min_value=14, max_value=365, value=90, step=14)
    chosen_models = st.multiselect("Select models to train", options=["Persistence baseline", "RandomForest", "LightGBM (optional)", "XGBoost (optional)"], default=["Persistence baseline", "RandomForest"])
    forecast_horizon = st.number_input("Forecast horizon (days)", min_value=7, max_value=180, value=30)
    run_train = st.button("Train & Evaluate")

with col2:
    st.header("Results")
    result_container = st.empty()

if run_train:
    t0 = time.time()
    df_prep = prepare_features(df)
    last_date = df_prep["date"].max()
    test_start = last_date - pd.Timedelta(days=int(test_days)-1)
    train_df = df_prep[df_prep["date"] < test_start].copy()
    test_df = df_prep[df_prep["date"] >= test_start].copy()

    if train_df.empty or test_df.empty:
        st.error("Train or test split empty — adjust test window or provide larger dataset.")
        st.stop()

    st.write("Training on dates:", train_df["date"].min().date(), "->", train_df["date"].max().date())
    st.write("Testing on dates:", test_df["date"].min().date(), "->", test_df["date"].max().date())

    results = {}
    artifacts = {}

    # Persistence baseline
    if "Persistence baseline" in chosen_models:
        test_df = test_df.copy()
        test_df["pred_persistence"] = test_df["lag_1"]
        metrics = evaluate_df(test_df["demand"].values, test_df["pred_persistence"].values)
        results["Persistence"] = metrics

    # Prepare chosen learners
    to_train = []
    if "RandomForest" in chosen_models:
        to_train.append(("RandomForest", "rf"))
    if "LightGBM (optional)" in chosen_models:
        if HAS_LGB:
            to_train.append(("LightGBM", "lgb"))
        else:
            st.warning("LightGBM not installed; skipping.")
    if "XGBoost (optional)" in chosen_models:
        if HAS_XGB:
            to_train.append(("XGBoost", "xgb"))
        else:
            st.warning("XGBoost not installed; skipping.")

    # Train each learner
    for disp_name, key in to_train:
        with st.spinner(f"Training {disp_name}..."):
            pipeline = build_pipeline(key)
            X_cols = ["price","is_promo","dayofweek","month","lag_1","lag_7","lag_14","lag_28","roll_mean_7","roll_mean_14","sku","region"]
            X_train = train_df[X_cols]; y_train = train_df["demand"]
            X_test = test_df[X_cols]; y_test = test_df["demand"]
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            metrics = evaluate_df(y_test.values, preds)
            results[disp_name] = metrics
            artifacts[disp_name] = pipeline
            st.success(f"{disp_name} trained — MAE: {metrics['MAE']:.2f}, RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%")

    # Leaderboard
    leaderboard = pd.DataFrame.from_dict(results, orient="index").reset_index().rename(columns={"index":"model"})
    leaderboard = leaderboard[["model","MAE","RMSE","MAPE"]].sort_values("MAE")
    result_container.subheader("Model comparison (lower is better)")
    result_container.dataframe(leaderboard.style.format({"MAE":"{:.2f}","RMSE":"{:.2f}","MAPE":"{:.2f}%"}))

    # Determine best model (lowest MAE)
    best_model_name = leaderboard.iloc[0]["model"]
    result_container.markdown(f"**Best model:** {best_model_name}")

    # Prepare plot_df: predicted values for best model or persistence
    if best_model_name == "Persistence":
        plot_df = test_df.copy()
        plot_df["predicted"] = plot_df["pred_persistence"]
    else:
        best_pipeline = artifacts[best_model_name]
        X_test = test_df[["price","is_promo","dayofweek","month","lag_1","lag_7","lag_14","lag_28","roll_mean_7","roll_mean_14","sku","region"]]
        plot_df = test_df.copy()
        plot_df["predicted"] = best_pipeline.predict(X_test)

    # Aggregated Actual vs Predicted
    agg_plot = plot_df.groupby("date")[["demand","predicted"]].sum().reset_index()
    fig = px.line(agg_plot, x="date", y=["demand","predicted"], labels={"value":"Units","variable":"series"}, title="Aggregated Actual vs Predicted (test period)")
    result_container.plotly_chart(fig, use_container_width=True)

    # Per-SKU view & forecast
    st.markdown("---")
    st.subheader("Per SKU-Region view & Forecast")
    sku_sel = st.selectbox("Select SKU", options=sorted(df["sku"].unique()))
    reg_sel = st.selectbox("Select Region", options=sorted(df["region"].unique()))
    per_mask = (plot_df["sku"]==sku_sel) & (plot_df["region"]==reg_sel)
    per_df = plot_df[per_mask].copy()
    if per_df.empty:
        st.info("No test records for selected SKU-region (maybe data too short).")
    else:
        fig2 = px.line(per_df, x="date", y=["demand","predicted"], title=f"{sku_sel} - {reg_sel} (test period)")
        st.plotly_chart(fig2, use_container_width=True)

    # Forecast generation
    st.markdown("### Forecast generation")
    horizon = int(forecast_horizon)
    if best_model_name == "Persistence":
        st.warning("Best model is Persistence. Forecast will use last observed demand as flat forecast.")
        forecast_rows = []
        for (sku, region), g in df.groupby(["sku","region"]):
            last_obs = g.sort_values("date").iloc[-1]
            last_d = last_obs["demand"]
            for h in range(1, horizon+1):
                forecast_rows.append({"date": last_obs["date"] + timedelta(days=h), "sku": sku, "region": region, "predicted": float(last_d)})
        forecast_df = pd.DataFrame(forecast_rows)
    else:
        best_pipeline = artifacts[best_model_name]
        futures = []
        for (sku, region), g in df.groupby(["sku","region"]):
            fdf = iterative_forecast(best_pipeline, g, sku, region, horizon=horizon)
            futures.append(fdf)
        forecast_df = pd.concat(futures).reset_index(drop=True)

    st.subheader(f"{horizon}-day Forecast (Best model: {best_model_name})")
    st.dataframe(forecast_df.head(200))

    agg_fc = forecast_df.groupby("date")["predicted"].sum().reset_index()
    fig3 = px.line(agg_fc, x="date", y="predicted", title=f"Aggregated {horizon}-day Forecast")
    st.plotly_chart(fig3, use_container_width=True)

    # Downloads
    st.markdown("---")
    st.subheader("Download artifacts")
    if best_model_name != "Persistence":
        model_path = "best_model_joblib.pkl"
        joblib.dump(artifacts[best_model_name], model_path)
        with open(model_path, "rb") as f:
            st.download_button("Download best model (joblib)", data=f, file_name="rastelli_best_model_joblib.pkl")
    else:
        st.info("Persistence baseline chosen — no ML model to download.")

    csv_buf = io.StringIO()
    forecast_df.to_csv(csv_buf, index=False)
    st.download_button("Download forecast CSV", data=csv_buf.getvalue(), file_name=f"rastelli_forecast_{horizon}d.csv", mime="text/csv")

    csv_report = leaderboard.to_csv(index=False)
    st.download_button("Download model comparison CSV", data=csv_report, file_name="rastelli_model_comparison.csv", mime="text/csv")

    t1 = time.time()
    st.success(f"Done. Total time: {t1 - t0:.1f} sec")

st.markdown("---")
st.markdown("Need this as a Databricks notebook, Dockerfile, or Azure deployment instructions? Ask and I'll provide it.")