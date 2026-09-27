import pytest
import pandas as pd
import numpy as np
from coldstart import history_hours, active_checks, apply, station_readiness, FULL_HOURS

def test_new_station_gets_only_basic_checks():
    df = pd.DataFrame([{"station_id": "S1", "ts": "2024-01-01 00:00:00", "rule_STEP_temp_c": True}])
    res = apply(df)
    assert res["rule_STEP_temp_c"].iloc[0] == False
    assert "STEP" in res["checks_missing"].iloc[0]

def test_24h_station_unlocks_step():
    df = pd.DataFrame([
        {"station_id": "S1", "ts": "2024-01-01 00:00:00", "rule_STEP_temp_c": True},
        {"station_id": "S1", "ts": "2024-01-02 01:00:00", "rule_STEP_temp_c": True}
    ])
    res = apply(df)
    assert res["rule_STEP_temp_c"].iloc[1] == True

def test_full_history_all_checks_active():
    t0 = pd.Timestamp("2024-01-01 00:00:00")
    t1 = t0 + pd.Timedelta(hours=FULL_HOURS + 5)
    df = pd.DataFrame([
        {"station_id": "S1", "ts": t0.isoformat(), "rule_DRIFT_temp_c": True},
        {"station_id": "S1", "ts": t1.isoformat(), "rule_DRIFT_temp_c": True}
    ])
    res = apply(df)
    assert res["rule_DRIFT_temp_c"].iloc[1] == True
    assert res["coverage"].iloc[1] == "full"

def test_coverage_labels():
    t0 = pd.Timestamp("2024-01-01 00:00:00")
    t1 = t0 + pd.Timedelta(hours=FULL_HOURS + 5)
    df = pd.DataFrame([
        {"station_id": "S1", "ts": t0.isoformat()},
        {"station_id": "S1", "ts": t1.isoformat()}
    ])
    res = apply(df)
    assert res["coverage"].iloc[0] == "provisional"
    assert res["coverage"].iloc[1] == "full"

def test_station_readiness_report():
    df = pd.DataFrame([{"station_id": "S1", "ts": "2024-01-01 00:00:00"}])
    res = station_readiness(df)
    assert "station_id" in res.columns
    assert "coverage" in res.columns
    assert "checks_active" in res.columns
