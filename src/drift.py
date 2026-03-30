import os
import pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset
from evidently.metrics import ValueDrift, DriftedColumnsCount

os.makedirs("reports", exist_ok=True)

ref_df = pd.read_csv("src/data/stock_reference.csv")[["y"]]
cur_df = pd.read_csv("src/data/stock_current.csv")[["y"]]

# Wrap DataFrames in Dataset with explicit column types
reference = Dataset.from_pandas(
    ref_df, data_definition=DataDefinition(numerical_columns=["y"])
)
current = Dataset.from_pandas(
    cur_df, data_definition=DataDefinition(numerical_columns=["y"])
)

report = Report([
    DataDriftPreset(),
    ValueDrift(column="y"),     # replaces ColumnDriftMetric
    DriftedColumnsCount(),      # gives drift share at dataset level
])


snapshot = report.run(reference, current)
snapshot.save_html("reports/drift.html")


result  = snapshot.dict()
metrics = result["metrics"]

# DriftedColumnsCount is at index 0
drift_share = metrics[0]["value"]["share"]   # 1.0 = 100% columns drifted

# ValueDrift is at index 1 — value IS the p-value (raw float)
p_value   = metrics[1]["value"]
threshold = metrics[1]["config"]["threshold"]  # 0.05
drift_detected = p_value < threshold           # True

print(f"Drift detected: {drift_detected} | Drifted columns share: {drift_share:.0%}")
print(f"K-S p-value: {p_value:.2e} (threshold: {threshold})")