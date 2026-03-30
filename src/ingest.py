import os
import pandas as pd
import yfinance as yf

TICKER = os.environ.get("TICKER", "TCS.NS")

ticker = yf.Ticker(TICKER)
df = ticker.history(period="5y").reset_index()[["Date", "Close"]]
df.columns = ["ds", "y"]
df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)

os.makedirs("src/data", exist_ok=True)
df.to_csv("src/data/stock.csv", index=False)

# Split into reference (older window) and current (last 30 days) for drift
cutoff = df["ds"].max() - pd.Timedelta(days=30)
df[df["ds"] < cutoff].tail(60).to_csv("src/data/stock_reference.csv", index=False)
df[df["ds"] >= cutoff].to_csv("src/data/stock_current.csv", index=False)

print(f"Ingested {len(df)} rows for {TICKER}")