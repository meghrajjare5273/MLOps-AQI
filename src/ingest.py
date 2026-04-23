"""
ingest.py — Fetch 5 years of daily OHLCV data for 10 NSE blue-chip stocks
and engineer the technical features used by the enhanced Prophet models.

Features added vs. the original (close-only) version:
  • volume          — raw daily volume (used as a regressor)
  • sma_20          — 20-day simple moving average of close
  • sma_50          — 50-day simple moving average of close
  • rsi_14          — 14-day Relative Strength Index
  • volatility_20   — 20-day rolling std of log-returns (realised vol)

All features are forward-filled then back-filled to handle rare missing
trading days, and saved alongside ds / y so train.py can read them directly.
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf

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


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return rsi


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators to a DataFrame that already has ds / y / volume."""
    df = df.copy().sort_values("ds").reset_index(drop=True)

    log_ret = np.log(df["y"] / df["y"].shift(1))

    df["sma_20"]        = df["y"].rolling(20, min_periods=5).mean()
    df["sma_50"]        = df["y"].rolling(50, min_periods=10).mean()
    df["rsi_14"]        = compute_rsi(df["y"], 14)
    df["volatility_20"] = log_ret.rolling(20, min_periods=5).std()

    # fill any leading NaNs produced by rolling windows
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    return df


all_frames: list[pd.DataFrame] = []

for ticker, name in TICKERS.items():
    try:
        raw  = yf.Ticker(ticker)
        hist = raw.history(period="5y").reset_index()[["Date", "Close", "Volume"]]
        hist.columns = ["ds", "y", "volume"]

        hist["ds"]     = pd.to_datetime(hist["ds"]).dt.tz_localize(None).dt.normalize()
        hist["ticker"] = ticker
        hist["name"]   = name

        hist = engineer_features(hist)

        safe = ticker.replace(".", "_")
        hist.to_csv(f"data/stocks/{safe}.csv", index=False)
        all_frames.append(hist)
        print(f"✓ {ticker} — {name} — {len(hist)} rows")
    except Exception as e:
        print(f"✗ {ticker} failed: {e}")

# Combined CSV
combined = pd.concat(all_frames, ignore_index=True)
combined.to_csv("data/stocks/all.csv", index=False)

# Per-ticker reference / current split (unchanged logic — drift.py only uses ds/y)
FEATURE_COLS = ["ds", "y", "volume", "sma_20", "sma_50", "rsi_14", "volatility_20"]

for ticker in TICKERS:
    safe   = ticker.replace(".", "_")
    single = pd.read_csv(f"data/stocks/{safe}.csv", parse_dates=["ds"])

    # keep only feature columns that exist (graceful if a col is missing)
    cols   = [c for c in FEATURE_COLS if c in single.columns]
    single = single[cols]

    cutoff = single["ds"].max() - pd.Timedelta(days=30)
    single[single["ds"] <= cutoff].tail(60).to_csv(
        f"data/stocks/{safe}_reference.csv", index=False
    )
    single[single["ds"] > cutoff].to_csv(
        f"data/stocks/{safe}_current.csv", index=False
    )

print(f"\n✅ {len(combined)} rows ingested across {len(TICKERS)} tickers.")