import os
import pickle
import dagshub
import mlflow
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

dagshub.init(repo_owner="meghrajjare5273", repo_name="AQI_MLOps", mlflow=True)

TICKER = os.environ.get("TICKER", "TCS.NS")
df = pd.read_csv("src/data/stock.csv")
df["ds"] = pd.to_datetime(df["ds"])

with mlflow.start_run():
    mlflow.log_param("ticker", TICKER)
    mlflow.log_param("seasonality_mode", "multiplicative")
    mlflow.log_param("training_rows", len(df))

    model = Prophet(
        seasonality_mode="multiplicative",
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
    )
    model.fit(df)

    # Cross-validation for real metric logging
    cv_df = cross_validation(model, initial="730 days", period="90 days", horizon="30 days")
    metrics = performance_metrics(cv_df)

    mlflow.log_metric("rmse", metrics["rmse"].mean())
    mlflow.log_metric("mae",  metrics["mae"].mean())
    mlflow.log_metric("mape", metrics["mape"].mean())

    print(f"RMSE: {metrics['rmse'].mean():.2f} | MAE: {metrics['mae'].mean():.2f}")

pickle.dump(model, open("model.pkl", "wb"))