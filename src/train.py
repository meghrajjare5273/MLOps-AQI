# src/train.py
import math
import os
import time
import pickle
import tempfile
import dagshub
import mlflow
import mlflow.pyfunc
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

dagshub.init(repo_owner="meghrajjare5273", repo_name="AQI_MLOps", mlflow=True)

TICKER   = os.environ.get("TICKER", "TCS.NS")
EXCHANGE = "NSE" if TICKER.endswith(".NS") else "BSE"
RUN_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
RUN_TS   = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

TMP             = tempfile.gettempdir()
FORECAST_PATH   = os.path.join(TMP, "forecast.png")
CV_HORIZON_PATH = os.path.join(TMP, "cv_horizon.png")

df = pd.read_csv("src/data/stock.csv")
df["ds"] = pd.to_datetime(df["ds"])


# ── Pyfunc wrapper for Prophet ─────────────────────────────────────────────
class ProphetWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        with open(context.artifacts["model_pkl"], "rb") as f:
            self.model = pickle.load(f)

    def predict(self, context, model_input):
        days   = int(model_input["days"].iloc[0]) if "days" in model_input.columns else 30
        future = self.model.make_future_dataframe(periods=days)
        fc     = self.model.predict(future)
        return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days)


# ── FIX 1: NaN/Inf guard — DagsHub rejects non-finite metric values ────────
def safe_metrics(d: dict) -> dict:
    return {
        k: v for k, v in d.items()
        if isinstance(v, (int, float)) and math.isfinite(float(v))
    }


# ── FIX 2: Retry wrapper — handles transient DagsHub API failures ──────────
def log_model_with_retry(retries: int = 3, delay: int = 15, **kwargs):
    for attempt in range(1, retries + 1):
        try:
            return mlflow.pyfunc.log_model(**kwargs)
        except Exception as e:
            print(f"log_model attempt {attempt}/{retries} failed: {e}")
            if attempt < retries:
                time.sleep(delay)
            else:
                raise


# ── Fetch last run's RMSE for delta tracking ──────────────────────────────
def get_last_rmse(ticker: str) -> float | None:
    try:
        client = mlflow.tracking.MlflowClient()
        runs = client.search_runs(
            experiment_ids=["0"],
            filter_string=f"tags.ticker = '{ticker}'",
            order_by=["start_time DESC"],
            max_results=2,
        )
        if len(runs) >= 2:
            return runs[1].data.metrics.get("rmse_mean")
    except Exception:
        return None
    return None


# ── Drift results (inline, attached to the same MLflow run) ───────────────
def read_drift_results() -> dict:
    try:
        from evidently import Report, Dataset, DataDefinition
        from evidently.presets import DataDriftPreset
        from evidently.metrics import ValueDrift, DriftedColumnsCount

        ref = pd.read_csv("src/data/stock_reference.csv")[["y"]]
        cur = pd.read_csv("src/data/stock_current.csv")[["y"]]

        reference = Dataset.from_pandas(
            ref, data_definition=DataDefinition(numerical_columns=["y"])
        )
        current = Dataset.from_pandas(
            cur, data_definition=DataDefinition(numerical_columns=["y"])
        )

        report   = Report([DataDriftPreset(), ValueDrift(column="y"), DriftedColumnsCount()])
        snapshot = report.run(reference, current)
        snapshot.save_html("reports/drift.html")

        result = snapshot.dict()["metrics"]
        return {
            "drift_detected":     int(result[1]["value"] < result[1]["config"]["threshold"]),
            "drift_p_value":      round(result[1]["value"], 6),
            "drift_threshold":    result[1]["config"]["threshold"],
            "drift_column_share": round(result[0]["value"]["share"], 4),
        }
    except Exception as e:
        print(f"Drift read failed: {e}")
        return {}


# ── Data quality metrics ──────────────────────────────────────────────────
price_latest     = float(df["y"].iloc[-1])
price_30d_ago    = float(df[df["ds"] >= df["ds"].max() - pd.Timedelta(days=30)]["y"].iloc[0])
price_change_30d = round((price_latest - price_30d_ago) / price_30d_ago * 100, 4)
# FIX 3: fill_method=None suppresses the pandas FutureWarning from pct_change()
price_volatility = round(df["y"].pct_change(fill_method=None).std() * 100, 4)
date_range_days  = (df["ds"].max() - df["ds"].min()).days
missing_values   = int(df["y"].isna().sum())

run_name = f"{TICKER} | {RUN_DATE} | {EXCHANGE}"

with mlflow.start_run(run_name=run_name) as run:

    # ── Tags ──────────────────────────────────────────────────────────────
    mlflow.set_tags({
        "ticker":     TICKER,
        "exchange":   EXCHANGE,
        "model_type": "prophet",
        "trigger":    os.environ.get("GITHUB_EVENT_NAME", "manual"),
        "run_date":   RUN_DATE,
        "git_sha":    os.environ.get("GITHUB_SHA", "local")[:8],
    })

    # ── Parameters ────────────────────────────────────────────────────────
    mlflow.log_params({
        "seasonality_mode":         "multiplicative",
        "weekly_seasonality":       True,
        "yearly_seasonality":       True,
        "daily_seasonality":        False,
        "cv_initial_days":          730,
        "cv_period_days":           90,
        "cv_horizon_days":          30,
        "training_rows":            len(df),
        "training_start":           str(df["ds"].min().date()),
        "training_end":             str(df["ds"].max().date()),
        "training_date_range_days": date_range_days,
        "missing_values":           missing_values,
    })

    # ── Data quality metrics (guarded against NaN/Inf) ────────────────────
    mlflow.log_metrics(safe_metrics({
        "data_price_latest":         price_latest,
        "data_price_change_30d_pct": price_change_30d,
        "data_price_volatility_pct": price_volatility,
    }))

    # ── Train ─────────────────────────────────────────────────────────────
    t_start = time.time()
    model = Prophet(
        seasonality_mode="multiplicative",
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
    )
    model.fit(df)
    training_duration = round(time.time() - t_start, 2)
    mlflow.log_metric("training_duration_seconds", training_duration)

    # ── Cross-validation ──────────────────────────────────────────────────
    cv_df   = cross_validation(model, initial="730 days", period="90 days", horizon="30 days")
    metrics = performance_metrics(cv_df)

    cv_df["horizon"]      = cv_df["ds"] - cv_df["cutoff"]
    cv_df["horizon_days"] = cv_df["horizon"].dt.days

    for metric in ["rmse", "mae", "mape"]:
        mlflow.log_metrics(safe_metrics({
            f"{metric}_mean": round(metrics[metric].mean(), 4),
            f"{metric}_std":  round(metrics[metric].std(),  4),
            f"{metric}_min":  round(metrics[metric].min(),  4),
            f"{metric}_max":  round(metrics[metric].max(),  4),
        }))

    for horizon, label in [(7, "7d"), (14, "14d"), (30, "30d")]:
        bucket = cv_df[cv_df["horizon_days"] <= horizon]
        if not bucket.empty:
            bm = performance_metrics(bucket)
            mlflow.log_metrics(safe_metrics({
                f"rmse_{label}": round(bm["rmse"].mean(), 4),
                f"mae_{label}":  round(bm["mae"].mean(),  4),
                f"mape_{label}": round(bm["mape"].mean(), 4),
            }))

    print(
        f"RMSE: {metrics['rmse'].mean():.2f} ± {metrics['rmse'].std():.2f} | "
        f"MAE: {metrics['mae'].mean():.2f} | MAPE: {metrics['mape'].mean():.4f}"
    )

    # ── Delta vs previous run ─────────────────────────────────────────────
    last_rmse = get_last_rmse(TICKER)
    if last_rmse is not None:
        delta = round(metrics["rmse"].mean() - last_rmse, 4)
        mlflow.log_metric("delta_rmse_vs_prev", delta)
        if delta < 0:
            status = "improved ✅"
        elif delta == 0.0:
            status = "unchanged ➡️"
        else:
            status = "degraded ⚠️"
        mlflow.set_tag("run_status", status.split()[0].lower())
        print(f"RMSE delta vs last run: {delta:+.2f} ({status})")

    # ── Drift metrics ─────────────────────────────────────────────────────
    drift = read_drift_results()
    if drift:
        mlflow.log_metrics(safe_metrics(drift))
        print(f"Drift detected: {bool(drift['drift_detected'])} | p-value: {drift['drift_p_value']:.4f}")

    # ── Artifact: forecast chart ──────────────────────────────────────────
    future   = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["ds"], df["y"], label="Actual", color="#1f77b4", linewidth=1)
    ax.plot(forecast["ds"], forecast["yhat"], label="Forecast", color="#ff7f0e", linewidth=1.5)
    ax.fill_between(
        forecast["ds"],
        forecast["yhat_lower"],
        forecast["yhat_upper"],
        alpha=0.2, color="#ff7f0e", label="Confidence interval",
    )
    ax.axvline(df["ds"].max(), color="grey", linestyle="--", linewidth=1, label="Train/Forecast split")
    ax.set_title(f"{TICKER} — Prophet Forecast | {RUN_TS}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (INR)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FORECAST_PATH, dpi=120)
    plt.close()
    mlflow.log_artifact(FORECAST_PATH, artifact_path="charts")

    # ── Artifact: CV error by horizon chart ──────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    metrics_sorted = metrics.sort_values("horizon")
    ax2.plot(metrics_sorted["horizon"].dt.days, metrics_sorted["rmse"], marker="o", label="RMSE")
    ax2.plot(metrics_sorted["horizon"].dt.days, metrics_sorted["mae"],  marker="s", label="MAE")
    ax2.set_title(f"{TICKER} — CV Error by Forecast Horizon")
    ax2.set_xlabel("Horizon (days)")
    ax2.set_ylabel("Error (INR)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(CV_HORIZON_PATH, dpi=120)
    plt.close()
    mlflow.log_artifact(CV_HORIZON_PATH, artifact_path="charts")

    # ── Artifact: drift report ────────────────────────────────────────────
    if os.path.exists("reports/drift.html"):
        mlflow.log_artifact("reports/drift.html", artifact_path="drift")

    # ── Log model artifact ────────────────────────────────────────────────
    pickle.dump(model, open("model.pkl", "wb"))

    # FIX 4: registered_model_name removed from log_model to prevent
    # mlflow.log-model.history tag growing beyond DagsHub's 8000-char limit.
    # Model is registered separately below via MlflowClient.
    model_info = log_model_with_retry(
        retries=3,
        delay=15,
        name="prophet-model",
        python_model=ProphetWrapper(),
        artifacts={"model_pkl": "model.pkl"},
        pip_requirements=["prophet", "pandas"],
    )

    # ── FIX 4 (cont.): Register model version via client ─────────────────
    model_name = f"stock-prophet-{TICKER.replace('.', '-').lower()}"
    client = mlflow.tracking.MlflowClient()
    try:
        client.create_registered_model(model_name)
    except Exception:
        pass  # model already exists in registry — safe to ignore
    client.create_model_version(
        name=model_name,
        source=model_info.model_uri,
        run_id=run.info.run_id,
    )

    print(f"✅ Run complete: {run.info.run_id}")