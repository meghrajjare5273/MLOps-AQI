from contextlib import asynccontextmanager
import os
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from huggingface_hub import hf_hub_download
from prophet import Prophet
import uvicorn

MODEL_PATH = Path("model.pkl")
REPO_ID = os.environ.get("HF_REPO_ID", "meghrajjare5273/stock-forecast")

model: Prophet | None = None


def load_model() -> Prophet:
    """Load model from disk, or pull latest from Hugging Face Hub."""
    global model
    if not MODEL_PATH.exists():
        print(f"model.pkl not found locally. Downloading from {REPO_ID}...")
        path = hf_hub_download(repo_id=REPO_ID, filename="model.pkl")
        MODEL_PATH.write_bytes(Path(path).read_bytes())
        print("Download complete.")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("Model loaded successfully.")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Stock Forecast API",
    version="2.0.0",
    description="Prophet-based stock price forecasting for NSE/BSE stocks.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ForecastRequest(BaseModel):
    days: int = Field(default=30, ge=1, le=365, description="Number of days to forecast")


class ForecastPoint(BaseModel):
    ds: str
    yhat: float
    yhat_lower: float
    yhat_upper: float


@app.get("/health", tags=["Meta"])
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.post("/predict", response_model=list[ForecastPoint], tags=["Forecast"])
def predict(req: ForecastRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded.")
    future = model.make_future_dataframe(periods=req.days)
    forecast = model.predict(future)
    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(req.days).copy()
    result["ds"] = result["ds"].dt.strftime("%Y-%m-%d")
    # round to 2 decimal places
    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        result[col] = result[col].round(2)
    return result.to_dict(orient="records")


@app.get("/historical", tags=["Data"])
def historical():
    """Return the last 90 days of training data for chart context."""
    csv_path = Path("src/data/stock.csv")
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Historical data not found. Run ingest.py first.")
    df = pd.read_csv(csv_path, parse_dates=["ds"])
    df = df.dropna().tail(90)
    df["ds"] = df["ds"].dt.strftime("%Y-%m-%d")
    df["y"] = df["y"].round(2)
    return df.to_dict(orient="records")


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)