import os
from datetime import datetime
from huggingface_hub import HfApi, ModelCard, ModelCardData

REPO_ID   = "meghrajjare5273/stock-forecast"
TICKER    = os.environ.get("TICKER", "TCS.NS")
RUN_DATE  = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

api = HfApi(token=os.environ["HF_TOKEN"])

# Create repo if it doesn't exist
api.create_repo(
    repo_id=REPO_ID,
    repo_type="model",
    exist_ok=True,
    private=False,
)

# Push model.pkl with a descriptive commit message
api.upload_file(
    path_or_fileobj="model.pkl",
    path_in_repo="model.pkl",
    repo_id=REPO_ID,
    repo_type="model",
    commit_message=f"chore: update model for {TICKER} [{RUN_DATE}]",
    commit_description=(
        f"Automated retraining triggered by GitHub Actions.\n"
        f"- Ticker: {TICKER}\n"
        f"- Run date: {RUN_DATE}\n"
        f"- Model: Prophet (multiplicative seasonality)\n"
        f"- Training data: 5 years of historical closing prices"
    ),
)

# Create/update model card with metadata
card_data = ModelCardData(
    language="en",
    license="mit",
    library_name="prophet",
    tags=["time-series", "forecasting", "stock", TICKER.lower()],
    datasets=[],
)

card_content = f"""---
{card_data.to_yaml()}
---

# Stock Forecast Model — {TICKER}

A [Prophet](https://facebook.github.io/prophet/) time-series forecasting model
trained on 5 years of historical closing prices for **{TICKER}**.

## Usage

```python
import pickle, requests
from prophet import Prophet

model: Prophet = pickle.load(open("model.pkl", "rb"))
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)
print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(30))
```

## Pipeline

Retrained daily via GitHub Actions at **2:00 AM IST**.  
Metrics (RMSE, MAE, MAPE) logged to [DagsHub MLflow](https://dagshub.com/meghrajjare5273/AQI_MLOps).

## Last Updated
{RUN_DATE}
"""

ModelCard(card_content).push_to_hub(REPO_ID, token=os.environ["HF_TOKEN"])

print(f"Model pushed to {REPO_ID} — {RUN_DATE}")