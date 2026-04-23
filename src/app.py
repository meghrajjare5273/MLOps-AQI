"""
app.py — FastAPI serving layer for the enhanced Prophet stock forecasting models.

Changes vs. the original:
  • /predict now supplies regressors (volume, rsi_14, volatility_20) to the
    future dataframe so Prophet can use them during inference. The last known
    values are forward-filled for the forecast horizon (standard practice for
    short-horizon extrapolation).
  • /historical now returns the full feature set for richer front-end charting.
  • Version bumped to 4.0.0.
"""

from contextlib import asynccontextmanager
import os
import pickle
from datetime import datetime
from pathlib import Path
import json as _json
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from huggingface_hub import hf_hub_download
from prophet import Prophet
import uvicorn

# ── Config ────────────────────────────────────────────────────────────────────
REPO_ID = os.environ.get("HF_REPO_ID", "meghrajjare5273/stock-forecast")

_script_dir   = Path(__file__).parent
_default_local = _script_dir / "models"

MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(_default_local)))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_TICKERS: dict[str, str] = {
    "TCS.NS":        "Tata Consultancy Services",
    "RELIANCE.NS":   "Reliance Industries",
    "INFY.NS":       "Infosys",
    "HDFCBANK.NS":   "HDFC Bank",
    "ICICIBANK.NS":  "ICICI Bank",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "BAJFINANCE.NS": "Bajaj Finance",
    "SBIN.NS":       "State Bank of India",
    "MARUTI.NS":     "Maruti Suzuki",
    "HCLTECH.NS":    "HCL Technologies",
}

# Regressor columns that the enhanced model expects
REGRESSOR_COLS = ["volume", "rsi_14", "volatility_20"]

models:    dict[str, Prophet]      = {}
hist_data: dict[str, pd.DataFrame] = {}   # last-known feature values for inference


def _load_model(ticker: str) -> Prophet:
    safe      = ticker.replace(".", "_")
    local_pkl = MODEL_DIR / f"{safe}.pkl"

    if local_pkl.exists():
        print(f"  ✓ {ticker} — loaded from local file ({local_pkl})")
        with open(local_pkl, "rb") as f:
            return pickle.load(f)

    print(f"  ↓ {ticker} — downloading from {REPO_ID} ...")
    cached_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"{safe}.pkl",
        force_download=False,
    )
    try:
        local_pkl.write_bytes(Path(cached_path).read_bytes())
    except OSError:
        pass

    with open(cached_path, "rb") as f:
        return pickle.load(f)


def _load_hist(ticker: str) -> pd.DataFrame:
    """Load the full feature CSV for a ticker; used to seed regressors."""
    safe     = ticker.replace(".", "_")
    csv_path = _script_dir / "data" / "stocks" / f"{safe}.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path, parse_dates=["ds"])
    df["ds"] = df["ds"].dt.normalize()
    return df.sort_values("ds").reset_index(drop=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"MODEL_DIR  : {MODEL_DIR}")
    print(f"HF_REPO_ID : {REPO_ID}")
    print(f"Loading {len(SUPPORTED_TICKERS)} models ...")

    for ticker in SUPPORTED_TICKERS:
        try:
            models[ticker]    = _load_model(ticker)
            hist_data[ticker] = _load_hist(ticker)
        except Exception as e:
            print(f"  ✗ {ticker} failed: {e}")

    print(f"Ready — {len(models)}/{len(SUPPORTED_TICKERS)} models loaded.\n")
    yield


app = FastAPI(
    title="Stock Forecast API",
    version="4.0.0",
    description=(
        "Enhanced Prophet-based stock price forecasting for 10 NSE blue-chip stocks. "
        "Models use multiplicative seasonality, NSE holidays, and technical regressors "
        "(volume, RSI-14, 20-day realised volatility)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class ForecastRequest(BaseModel):
    ticker: str = Field(
        default="TCS.NS",
        description=f"NSE ticker symbol. Supported: {list(SUPPORTED_TICKERS.keys())}",
    )
    days: int = Field(default=30, ge=1, le=365, description="Number of days to forecast")

    @field_validator("ticker")
    @classmethod
    def ticker_must_be_supported(cls, v: str) -> str:
        if v not in SUPPORTED_TICKERS:
            raise ValueError(
                f"Ticker '{v}' not supported. "
                f"Choose from: {list(SUPPORTED_TICKERS.keys())}"
            )
        return v


class ForecastPoint(BaseModel):
    ds:          str
    yhat:        float
    yhat_lower:  float
    yhat_upper:  float


# ── Helpers ───────────────────────────────────────────────────────────────────
def _build_future_with_regressors(
    model: Prophet,
    df_hist: pd.DataFrame,
    days: int,
) -> pd.DataFrame:
    """
    Build the future dataframe and populate regressors.

    Strategy: forward-fill the last known regressor values across the entire
    forecast horizon. This is the standard short-horizon approach — it keeps
    the signal from the most recent regime without extrapolating volatile
    indicators blindly.
    """
    future = model.make_future_dataframe(periods=days, freq="B")

    has_regressors = not df_hist.empty and all(
        c in df_hist.columns for c in REGRESSOR_COLS
    )

    if has_regressors:
        reg_df = df_hist[["ds"] + REGRESSOR_COLS].copy()
        reg_df["ds"] = pd.to_datetime(reg_df["ds"]).dt.normalize()

        # left-join historical regressors; future dates get NaN then ffill
        future["ds"] = pd.to_datetime(future["ds"]).dt.normalize()
        future = future.merge(reg_df, on="ds", how="left")
        future[REGRESSOR_COLS] = future[REGRESSOR_COLS].ffill().bfill()
    else:
        # Fallback: zero-fill so the model still runs (regressors ~ neutral)
        for col in REGRESSOR_COLS:
            future[col] = 0.0

    return future


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Meta"])
def health():
    return {
        "status":            "ok",
        "models_loaded":     len(models),
        "model_dir":         str(MODEL_DIR),
        "supported_tickers": list(SUPPORTED_TICKERS.keys()),
        "loaded_tickers":    list(models.keys()),
        "timestamp":         datetime.utcnow().isoformat() + "Z",
    }


@app.get("/tickers", tags=["Meta"])
def list_tickers():
    return [
        {"ticker": t, "name": n, "model_loaded": t in models}
        for t, n in SUPPORTED_TICKERS.items()
    ]


@app.post("/predict", response_model=list[ForecastPoint], tags=["Forecast"])
def predict(req: ForecastRequest):
    if req.ticker not in models:
        raise HTTPException(
            status_code=503,
            detail=f"Model for '{req.ticker}' is not loaded. Check /health.",
        )

    model    = models[req.ticker]
    df_hist  = hist_data.get(req.ticker, pd.DataFrame())
    future   = _build_future_with_regressors(model, df_hist, req.days)
    forecast = model.predict(future)

    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(req.days).copy()
    result["ds"] = result["ds"].dt.strftime("%Y-%m-%d")
    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        result[col] = result[col].round(2)
    return result.to_dict(orient="records")


@app.get("/historical", tags=["Data"])
def historical(ticker: str = "TCS.NS"):
    if ticker not in SUPPORTED_TICKERS:
        raise HTTPException(status_code=400, detail=f"Ticker '{ticker}' not supported.")

    safe     = ticker.replace(".", "_")
    csv_path = _script_dir / "data" / "stocks" / f"{safe}.csv"

    if not csv_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Historical data for '{ticker}' not found. Run ingest.py first.",
        )

    df = pd.read_csv(csv_path, parse_dates=["ds"]).tail(90)
    df["ds"] = df["ds"].dt.strftime("%Y-%m-%d")

    # round numeric columns for cleaner JSON
    for col in ["y", "sma_20", "sma_50", "rsi_14", "volatility_20"]:
        if col in df.columns:
            df[col] = df[col].round(2)

    return {
        "ticker": ticker,
        "name":   SUPPORTED_TICKERS[ticker],
        "data":   df.to_dict(orient="records"),
    }


@app.get("/drift", tags=["Monitoring"])
def drift_summary():
    summary_path = _script_dir / "reports" / "drift_summary.json"
    if not summary_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Drift summary not found. Run drift.py first.",
        )
    with open(summary_path) as f:
        return _json.load(f)


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)