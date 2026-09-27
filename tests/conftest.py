import sys
import os
import sqlite3
import pytest
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

@pytest.fixture
def sample_stations():
    return pd.DataFrame([
        {"station_id": "AWS01", "lat": 12.97, "lon": 77.59, "elevation_m": 920.0},
        {"station_id": "AWS02", "lat": 13.00, "lon": 77.60, "elevation_m": 910.0},
        {"station_id": "AWS03", "lat": 12.95, "lon": 77.58, "elevation_m": 930.0},
        {"station_id": "AWS04", "lat": 12.98, "lon": 77.62, "elevation_m": 900.0},
        {"station_id": "AWS05", "lat": 12.96, "lon": 77.55, "elevation_m": 940.0},
    ])

@pytest.fixture
def sample_observations():
    dates = pd.date_range("2024-01-01 00:00:00", periods=48, freq="h", tz="UTC")
    data = []
    for sid in ["AWS01", "AWS02", "AWS03", "AWS04", "AWS05"]:
        for dt in dates:
            data.append({
                "station_id": sid,
                "ts": dt,
                "temp_c": 25.0 + np.sin(dt.hour / 24.0 * 2 * np.pi) * 5,
                "rh_pct": 50.0 - np.sin(dt.hour / 24.0 * 2 * np.pi) * 20,
                "pressure_hpa": 910.0,
                "dew_point_c": 13.0
            })
    return pd.DataFrame(data)

@pytest.fixture
def sample_observations_with_faults(sample_observations):
    df = sample_observations.copy()
    # Inject faults
    # Dead
    df.loc[(df["station_id"] == "AWS01") & (df["ts"] >= "2024-01-02"), ["temp_c", "rh_pct", "pressure_hpa"]] = np.nan
    # Stuck
    df.loc[(df["station_id"] == "AWS02") & (df["ts"] >= "2024-01-01 10:00:00") & (df["ts"] < "2024-01-01 18:00:00"), "temp_c"] = 28.0
    # Range
    df.loc[(df["station_id"] == "AWS03") & (df["ts"] == "2024-01-01 12:00:00"), "temp_c"] = 60.0
    # Step
    df.loc[(df["station_id"] == "AWS04") & (df["ts"] == "2024-01-01 12:00:00"), "temp_c"] = 40.0
    return df

@pytest.fixture
def db_connection():
    con = sqlite3.connect(":memory:")
    # Schemas will be initialized by the modules that need them
    yield con
    con.close()
