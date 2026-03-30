import pickle
from datetime import datetime
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from prophet import Prophet
import uvicorn
app = FastAPI(title="Stock Forecast API", version="1.0.0")

with open("model.pkl", "rb") as f:
    model: Prophet = pickle.load(f)

class ForecastRequest(BaseModel):
    days: int = 30

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

@app.post("/predict")
def predict(req: ForecastRequest):
    future   = model.make_future_dataframe(periods=req.days)
    forecast = model.predict(future)
    result   = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(req.days)
    result["ds"] = result["ds"].dt.strftime("%Y-%m-%d")
    return result.to_dict(orient="records")


if __name__ == "__main__":
    uvicorn.run(app, port=8080)