import pytest
import pandas as pd
import numpy as np
from repair import build_feed, score, MIN_FAULT_P

def test_healthy_reading_passes_through():
    df = pd.DataFrame([{
        "station_id": "S1", "ts": "2024-01-01", "temp_c": 25.0, 
        "rh_pct": 50, "pressure_hpa": 1013, "flagged": False, "score": 0.1
    }])
    feed = build_feed(df)
    assert feed["temp_c_method"].iloc[0] == "measured"
    assert feed["confidence"].iloc[0] == 1.0
    assert feed["quality"].iloc[0] == "pass"

def test_dead_reading_withheld():
    df = pd.DataFrame([{
        "station_id": "S1", "ts": "2024-01-01", "temp_c": np.nan,
        "rh_pct": 50, "pressure_hpa": 1013, "flagged": True, "score": 0.9,
        "rule_DEAD_missing": True
    }])
    feed = build_feed(df)
    assert feed["temp_c_method"].iloc[0] == "withheld"

def test_confidence_range():
    df = pd.DataFrame([{
        "station_id": "S1", "ts": "2024-01-01", "temp_c": 25.0,
        "rh_pct": 50, "pressure_hpa": 1013, "flagged": False, "score": 0.1,
        "nbr_temp_c": 5.0
    }])
    feed = build_feed(df)
    conf = feed["confidence"].iloc[0]
    assert 0.0 <= conf <= 1.0

def test_quality_labels():
    df = pd.DataFrame([{
        "station_id": "S1", "ts": "2024-01-01", "temp_c": 25.0,
        "rh_pct": 50, "pressure_hpa": 1013, "flagged": True, "score": MIN_FAULT_P - 0.1
    }])
    feed = build_feed(df)
    assert feed["quality"].iloc[0] == "flagged-kept"
