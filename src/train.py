"""
train.py — Enhanced Prophet training with:
  • multiplicative seasonality  (handles price-proportional variance)
  • higher changepoint_prior_scale (0.2) to track recent reversals
  • NSE market holidays          (Prophet holiday component)
  • volume, rsi_14, volatility_20 as extra regressors
  • weekly + yearly seasonality (monthly added as custom Fourier term)
  • MLflow / DagsHub metric logging (RMSE, MAE, MAPE) — unchanged API

Outputs:  data/stocks/<TICKER>_model.pkl  (one file per ticker)
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import mlflow
import dagshub
from pathlib import Path
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

# ── DagsHub / MLflow ──────────────────────────────────────────────────────────
dagshub.init(
    repo_owner=os.environ.get("DAGSHUB_USER", "meghrajjare5273"),
    repo_name=os.environ.get("DAGSHUB_REPO", "mlops-aqi"),
    mlflow=True,
)

TICKERS: dict[str, str] = {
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

os.makedirs("data/stocks", exist_ok=True)


# ── NSE Public Holidays (2020-2027) ──────────────────────────────────────────
# Source: NSE India official holiday calendar. Add future years as needed.
NSE_HOLIDAYS = pd.DataFrame({
    "holiday": "NSE_Holiday",
    "ds": pd.to_datetime([
        # 2020
        "2020-01-26","2020-02-21","2020-03-10","2020-04-02","2020-04-06",
        "2020-04-10","2020-04-14","2020-05-01","2020-10-02","2020-11-16",
        "2020-11-30","2020-12-25",
        # 2021
        "2021-01-26","2021-03-11","2021-03-29","2021-04-02","2021-04-14",
        "2021-04-21","2021-05-13","2021-07-21","2021-08-19","2021-09-10",
        "2021-10-02","2021-10-15","2021-11-04","2021-11-05","2021-11-19",
        "2021-12-24",
        # 2022
        "2022-01-26","2022-03-01","2022-03-18","2022-04-14","2022-04-15",
        "2022-05-03","2022-08-09","2022-08-15","2022-08-31","2022-10-02",
        "2022-10-05","2022-10-24","2022-10-26","2022-11-08","2022-12-26",
        # 2023
        "2023-01-26","2023-03-07","2023-03-30","2023-04-04","2023-04-07",
        "2023-04-14","2023-04-22","2023-05-01","2023-06-28","2023-08-15",
        "2023-09-19","2023-10-02","2023-10-24","2023-11-14","2023-11-27",
        "2023-12-25",
        # 2024
        "2024-01-22","2024-01-26","2024-03-08","2024-03-25","2024-03-29",
        "2024-04-11","2024-04-14","2024-04-17","2024-04-21","2024-05-01",
        "2024-05-20","2024-06-17","2024-07-17","2024-08-15","2024-10-02",
        "2024-10-14","2024-11-01","2024-11-15","2024-11-20","2024-12-25",
        # 2025
        "2025-01-26","2025-02-26","2025-03-14","2025-03-31","2025-04-10",
        "2025-04-14","2025-04-18","2025-05-01","2025-08-15","2025-08-27",
        "2025-10-02","2025-10-21","2025-10-22","2025-11-05","2025-12-25",
        # 2026
        "2026-01-26","2026-02-26","2026-03-20","2026-03-31","2026-04-02",
        "2026-04-03","2026-04-14","2026-05-01","2026-08-17","2026-10-02",
        "2026-10-14","2026-11-04","2026-12-25",
        # 2027
        "2027-01-26","2027-03-22","2027-04-01","2027-04-16","2027-04-23",
        "2027-05-03","2027-08-16","2027-10-02","2027-10-25","2027-11-15",
        "2027-12-24",
    ]),
    "lower_window": 0,
    "upper_window": 1,
})


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def build_model() -> Prophet:
    """Return a configured Prophet model with all enhancements."""
    m = Prophet(
        # ── Core tuning ───────────────────────────────────────────────────
        seasonality_mode="multiplicative",   # variance scales with price level
        changepoint_prior_scale=0.2,         # was default 0.05 — allows sharper turns
        seasonality_prior_scale=15.0,        # slightly more expressive seasonality
        holidays_prior_scale=10.0,
        # ── Seasonality components ────────────────────────────────────────
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,             # daily is noise on stock data
        holidays=NSE_HOLIDAYS,
    )
    # Monthly seasonality as a custom Fourier term (Prophet doesn't expose it natively)
    m.add_seasonality(name="monthly", period=30.5, fourier_order=5, mode="multiplicative")

    # ── Extra regressors ──────────────────────────────────────────────────
    # standardize=True lets Prophet z-score them internally so scale doesn't matter
    m.add_regressor("volume",        standardize=True, mode="multiplicative")
    m.add_regressor("rsi_14",        standardize=True, mode="additive")
    m.add_regressor("volatility_20", standardize=True, mode="multiplicative")

    return m


FEATURE_COLS = ["ds", "y", "volume", "rsi_14", "volatility_20"]


for ticker, name in TICKERS.items():
    safe     = ticker.replace(".", "_")
    csv_path = Path(f"data/stocks/{safe}.csv")

    if not csv_path.exists():
        print(f"⚠  {ticker}: CSV not found — run ingest.py first")
        continue

    df = pd.read_csv(csv_path, parse_dates=["ds"])

    # Verify all required columns are present
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"⚠  {ticker}: missing columns {missing} — re-run ingest.py")
        continue

    train_df = df[FEATURE_COLS].dropna()
    print(f"\n── {ticker} ({name}) ── {len(train_df)} rows")

    with mlflow.start_run(run_name=f"{ticker}_enhanced_prophet"):
        mlflow.set_tag("ticker",          ticker)
        mlflow.set_tag("model_type",      "Prophet_enhanced")
        mlflow.set_tag("seasonality_mode","multiplicative")
        mlflow.log_param("changepoint_prior_scale", 0.2)
        mlflow.log_param("seasonality_prior_scale", 15.0)
        mlflow.log_param("regressors",    "volume,rsi_14,volatility_20")
        mlflow.log_param("holidays",      "NSE_India")
        mlflow.log_param("training_rows", len(train_df))

        model = build_model()
        model.fit(train_df)

        # ── In-sample metrics ─────────────────────────────────────────────
        future   = model.make_future_dataframe(periods=0, freq="B")
        # attach regressors to the future frame
        future   = future.merge(train_df[["ds", "volume", "rsi_14", "volatility_20"]],
                                on="ds", how="left")
        future[["volume", "rsi_14", "volatility_20"]] = \
            future[["volume", "rsi_14", "volatility_20"]].ffill().bfill()

        forecast = model.predict(future)
        merged   = train_df.merge(forecast[["ds", "yhat"]], on="ds", how="inner")

        actual    = merged["y"].values
        predicted = merged["yhat"].values

        rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
        mae  = float(mean_absolute_error(actual, predicted))
        mape_val = mape(actual, predicted)

        mlflow.log_metric("rmse", round(rmse, 4))
        mlflow.log_metric("mae",  round(mae,  4))
        mlflow.log_metric("mape", round(mape_val, 4))

        print(f"   RMSE={rmse:.2f}  MAE={mae:.2f}  MAPE={mape_val:.2f}%")

        # ── Persist model ─────────────────────────────────────────────────
        pkl_path = f"data/stocks/{safe}_model.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(model, f)
        print(f"   ✓ saved → {pkl_path}")

print("\n✅ All models trained.")