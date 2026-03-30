"""
ingest.py — Step 1 of the AQI MLOps Pipeline
---------------------------------------------
Fetches current weather + air quality data for Pune from the WeatherStack API,
calculates the Indian CPCB AQI (best-effort, using snapshot μg/m³ values in place
of the official 24-hr averages), and appends one row to data/aqi.csv.

CPCB Reference:
  https://cpcb.nic.in/National-Air-Quality-Index/
  Sub-index is computed per pollutant via linear interpolation across breakpoints.
  Final AQI = max(all sub-indices with valid data).

WeatherStack free plan limitation:
  Only the /current endpoint is available. One API call = one daily snapshot.
  Data accumulates one row per pipeline run.
"""

import os
import sys
import requests
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY   = os.environ["WEATHERSTACK_API_KEY"]
LOCATION  = "Pune"
UNITS     = "m"           # Metric: °C, km/h, mm, km
CSV_PATH  = Path("data/aqi.csv")

# ---------------------------------------------------------------------------
# CPCB AQI Breakpoints
# Format: list of (C_Lo, C_Hi, AQI_Lo, AQI_Hi) tuples, low→high
# Reference: CPCB National AQI Technical Document (2014)
# ---------------------------------------------------------------------------

BREAKPOINTS = {
    # PM2.5 — 24-hr avg μg/m³ (we use snapshot as best-effort)
    "pm2_5": [
        (0,    30,   0,   50),
        (30,   60,  51,  100),
        (60,   90, 101,  200),
        (90,  120, 201,  300),
        (120, 250, 301,  400),
        (250, 380, 401,  500),
    ],
    # PM10 — 24-hr avg μg/m³
    "pm10": [
        (0,    50,   0,   50),
        (50,  100,  51,  100),
        (100, 250, 101,  200),
        (250, 350, 201,  300),
        (350, 430, 301,  400),
        (430, 600, 401,  500),
    ],
    # NO2 — 24-hr avg μg/m³
    "no2": [
        (0,    40,   0,   50),
        (40,   80,  51,  100),
        (80,  180, 101,  200),
        (180, 280, 201,  300),
        (280, 400, 301,  400),
        (400, 800, 401,  500),
    ],
    # SO2 — 24-hr avg μg/m³
    "so2": [
        (0,    40,   0,   50),
        (40,   80,  51,  100),
        (80,  380, 101,  200),
        (380, 800, 201,  300),
        (800,1600, 301,  400),
        (1600,2100,401,  500),
    ],
    # O3 — 8-hr avg μg/m³
    "o3": [
        (0,    50,   0,   50),
        (50,  100,  51,  100),
        (100, 168, 101,  200),
        (168, 208, 201,  300),
        (208, 748, 301,  400),
        (748,1000, 401,  500),
    ],
    # CO — WeatherStack returns μg/m³; CPCB breakpoints are in mg/m³.
    # We divide by 1000 before lookup. Key here is in mg/m³.
    "co_mg": [
        (0,    1.0,   0,   50),
        (1.0,  2.0,  51,  100),
        (2.0, 10.0, 101,  200),
        (10.0,17.0, 201,  300),
        (17.0,34.0, 301,  400),
        (34.0,46.0, 401,  500),
    ],
}


def compute_sub_index(concentration: float, breakpoints: list) -> float | None:
    """
    Linear interpolation of AQI sub-index for a given concentration.
    Returns None if concentration is outside all defined breakpoint ranges.

    Formula (CPCB):
        AQI_p = ((AQI_Hi - AQI_Lo) / (C_Hi - C_Lo)) * (C_p - C_Lo) + AQI_Lo
    """
    for (c_lo, c_hi, aqi_lo, aqi_hi) in breakpoints:
        if c_lo <= concentration <= c_hi:
            return ((aqi_hi - aqi_lo) / (c_hi - c_lo)) * (concentration - c_lo) + aqi_lo
    return None  # out of range — pollutant not used for final AQI


def calculate_cpcb_aqi(air_quality: dict) -> dict:
    """
    Calculates CPCB AQI from the air_quality dict returned by WeatherStack.
    Returns a dict with individual sub-indices and the final AQI.

    WeatherStack field → pollutant:
        pm2_5  → PM2.5
        pm10   → PM10
        no2    → NO2
        so2    → SO2
        o3     → O3
        co     → CO (μg/m³, converted to mg/m³ for CPCB table)
    """
    def safe_float(val):
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    # Extract raw concentrations
    raw = {
        "pm2_5": safe_float(air_quality.get("pm2_5")),
        "pm10":  safe_float(air_quality.get("pm10")),
        "no2":   safe_float(air_quality.get("no2")),
        "so2":   safe_float(air_quality.get("so2")),
        "o3":    safe_float(air_quality.get("o3")),
        # CO: WeatherStack → μg/m³; convert to mg/m³ for CPCB table
        "co_mg": safe_float(air_quality.get("co")) / 1000
                 if safe_float(air_quality.get("co")) is not None else None,
    }

    sub_indices = {}
    for pollutant, concentration in raw.items():
        if concentration is not None and pollutant in BREAKPOINTS:
            idx = compute_sub_index(concentration, BREAKPOINTS[pollutant])
            if idx is not None:
                # Store under a clean label (strip _mg suffix for display)
                label = pollutant.replace("_mg", "")
                sub_indices[label] = round(idx, 2)

    final_aqi = max(sub_indices.values()) if sub_indices else None

    return {
        "aqi_cpcb":        round(final_aqi, 2) if final_aqi else None,
        "aqi_sub_pm2_5":   sub_indices.get("pm2_5"),
        "aqi_sub_pm10":    sub_indices.get("pm10"),
        "aqi_sub_no2":     sub_indices.get("no2"),
        "aqi_sub_so2":     sub_indices.get("so2"),
        "aqi_sub_o3":      sub_indices.get("o3"),
        "aqi_sub_co":      sub_indices.get("co"),
    }


def fetch_weatherstack(api_key: str, location: str, units: str = "m") -> dict:
    """
    Calls the WeatherStack /current endpoint.
    Raises RuntimeError on API-level errors (error codes in JSON body).
    Raises requests.HTTPError on HTTP-level failures.
    """
    url = "http://api.weatherstack.com/current"
    params = {
        "access_key": api_key,
        "query":      location,
        "units":      units,
    }

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()  # 4xx / 5xx → HTTPError

    data = resp.json()

    # WeatherStack returns HTTP 200 even on errors — check the body
    if not data.get("success", True) or "error" in data:
        err = data.get("error", {})
        raise RuntimeError(
            f"WeatherStack API error {err.get('code')}: "
            f"{err.get('type')} — {err.get('info')}"
        )

    return data


def build_row(api_response: dict) -> dict:
    """
    Flattens the WeatherStack response into a single flat dict (one CSV row).
    Calculates CPCB AQI and tags the row with a UTC timestamp as `ds` (Prophet).
    """
    current  = api_response["current"]
    location = api_response["location"]
    aq       = current.get("air_quality", {})

    # Prophet requires a `ds` column (datetime) and `y` column (target)
    ds = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    cpcb = calculate_cpcb_aqi(aq)

    row = {
        # --- Prophet columns ---
        "ds": ds,
        "y":  cpcb["aqi_cpcb"],   # CPCB AQI = Prophet target

        # --- CPCB AQI breakdown ---
        **cpcb,

        # --- Raw pollutant concentrations (μg/m³) ---
        "co":   aq.get("co"),
        "no2":  aq.get("no2"),
        "o3":   aq.get("o3"),
        "so2":  aq.get("so2"),
        "pm2_5":aq.get("pm2_5"),
        "pm10": aq.get("pm10"),
        "us_epa_index":   aq.get("us-epa-index"),
        "gb_defra_index": aq.get("gb-defra-index"),

        # --- Weather context (useful as Prophet regressors later) ---
        "temperature":  current.get("temperature"),
        "humidity":     current.get("humidity"),
        "wind_speed":   current.get("wind_speed"),
        "wind_dir":     current.get("wind_dir"),
        "pressure":     current.get("pressure"),
        "precip":       current.get("precip"),
        "cloudcover":   current.get("cloudcover"),
        "visibility":   current.get("visibility"),
        "uv_index":     current.get("uv_index"),
        "feelslike":    current.get("feelslike"),

        # --- Metadata ---
        "location_name":    location.get("name"),
        "observation_time": current.get("observation_time"),
    }

    return row


def append_to_csv(row: dict, csv_path: Path) -> int:
    """
    Appends `row` to the CSV at `csv_path`, creating the file if it doesn't exist.
    Returns the total number of rows after appending (excluding header).
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    new_df = pd.DataFrame([row])

    if csv_path.exists() and csv_path.stat().st_size > 0:
        existing = pd.read_csv(csv_path)

        # Deduplicate: skip if we already have a row for today's date
        if row["ds"] in existing["ds"].values:
            print(f"[ingest] Row for {row['ds']} already exists — skipping append.")
            return len(existing)

        updated = pd.concat([existing, new_df], ignore_index=True)
    else:
        updated = new_df

    updated.to_csv(csv_path, index=False)
    return len(updated)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"[ingest] Fetching weather + AQI for '{LOCATION}' from WeatherStack...")

    try:
        api_response = fetch_weatherstack(API_KEY, LOCATION, UNITS)
    except RuntimeError as e:
        print(f"[ingest] ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except requests.RequestException as e:
        print(f"[ingest] HTTP ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    row = build_row(api_response)

    print(f"[ingest] Date        : {row['ds']}")
    print(f"[ingest] CPCB AQI   : {row['y']} (dominant sub-index)")
    print(f"[ingest]   PM2.5 sub : {row['aqi_sub_pm2_5']}")
    print(f"[ingest]   PM10  sub : {row['aqi_sub_pm10']}")
    print(f"[ingest]   NO2   sub : {row['aqi_sub_no2']}")
    print(f"[ingest]   SO2   sub : {row['aqi_sub_so2']}")
    print(f"[ingest]   O3    sub : {row['aqi_sub_o3']}")
    print(f"[ingest]   CO    sub : {row['aqi_sub_co']}")
    print(f"[ingest] Temperature : {row['temperature']} °C | Humidity: {row['humidity']}%")

    if row["y"] is None:
        print(
            "[ingest] WARNING: Could not calculate CPCB AQI — all pollutant concentrations "
            "were out of range or missing. Row will be written with y=null.",
            file=sys.stderr,
        )

    total_rows = append_to_csv(row, CSV_PATH)
    print(f"[ingest] Appended to {CSV_PATH}. Total rows: {total_rows}")


if __name__ == "__main__":
    main()