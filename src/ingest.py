# src/ingest.py
import os
import pandas as pd
import yfinance as yf

# Top NSE stocks (.NS) + BSE-only large caps (.BO)
TICKERS = {
    # NSE — Nifty 50 heavyweights
    "TCS.NS":          "Tata Consultancy Services",
    "RELIANCE.NS":     "Reliance Industries",
    "INFY.NS":         "Infosys",
    "HDFCBANK.NS":     "HDFC Bank",
    "ICICIBANK.NS":    "ICICI Bank",
    "HINDUNILVR.NS":   "Hindustan Unilever",
    "WIPRO.NS":        "Wipro",
    "BAJFINANCE.NS":   "Bajaj Finance",
    "SBIN.NS":         "State Bank of India",
    "ADANIENT.NS":     "Adani Enterprises",
    "MARUTI.NS":       "Maruti Suzuki",
    "TMCV.NS":   "Tata Motors",
    "HCLTECH.NS":      "HCL Technologies",
    "ASIANPAINT.NS":   "Asian Paints",
    "TITAN.NS":        "Titan Company",
    # BSE-only large caps (.BO)
    "BAJAJFINSV.BO":   "Bajaj Finserv",
    "ULTRACEMCO.BO":   "UltraTech Cement",
    "NTPC.BO":         "NTPC",
    "POWERGRID.BO":    "Power Grid Corp",
    "ONGC.BO":         "ONGC",
}

os.makedirs("src/data", exist_ok=True)
os.makedirs("src/data/stocks", exist_ok=True)

all_frames = []

for ticker, name in TICKERS.items():
    try:
        raw = yf.Ticker(ticker)
        df = raw.history(period="5y").reset_index()[["Date", "Close"]]
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)
        df["ticker"] = ticker
        df["name"] = name
        df.to_csv(f"src/data/stocks/{ticker.replace('.', '_')}.csv", index=False)
        all_frames.append(df)
        print(f"✅ {ticker} ({name}): {len(df)} rows")
    except Exception as e:
        print(f"❌ {ticker} failed: {e}")

# Combined CSV used by Gemma fine-tuning
combined = pd.concat(all_frames, ignore_index=True)
combined.to_csv("src/data/stock_all.csv", index=False)

# Keep single-stock files for Prophet (uses stock.csv)
# Default ticker for Prophet stays as TCS.NS
default_ticker = os.environ.get("TICKER", "TCS.NS")
single = combined[combined["ticker"] == default_ticker][["ds", "y"]]
single.to_csv("src/data/stock.csv", index=False)

# Drift reference/current split (Prophet unchanged)
cutoff = single["ds"].max() - pd.Timedelta(days=30)
single[single["ds"] < cutoff].tail(60).to_csv("src/data/stock_reference.csv", index=False)
single[single["ds"] >= cutoff].to_csv("src/data/stock_current.csv", index=False)

print(f"\nTotal rows across all tickers: {len(combined)}")