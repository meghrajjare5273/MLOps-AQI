import dagshub
import mlflow
import pandas as pd
from prophet import Prophet

dagshub.init(repo_owner='meghrajjare5273', repo_name='AQI_MLOps', mlflow=True)

df = pd.read_csv("data/aqi.csv")
with mlflow.start_run():
    model = Prophet(seasonality_mode="multiplicative")
    model.fit(df)
    mlflow.log_param("seasonality_mode", "multiplicative")
    mlflow.log_metric("data_points", len(df))

import pickle
pickle.dump(model, open("model.pkl", "wb"))