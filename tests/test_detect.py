import pytest
import pandas as pd
import numpy as np
from detect import apply_rules, describe, climatology_residuals, isolation_scores

def test_range_check_flags_extreme_temp():
    """temp=60C should flag RANGE."""
    df = pd.DataFrame([{"station_id": "S1", "ts": "2024-01-01", "temp_c": 60.0, "rh_pct": 50, "pressure_hpa": 1013, "dew_point_c": 15.0}])
    res = apply_rules(df)
    assert res["rule_RANGE_temp_c"].iloc[0] == True

def test_range_check_passes_normal():
    """temp=25C should pass."""
    df = pd.DataFrame([{"station_id": "S1", "ts": "2024-01-01", "temp_c": 25.0, "rh_pct": 50, "pressure_hpa": 1013, "dew_point_c": 15.0}])
    res = apply_rules(df)
    assert res["rule_RANGE_temp_c"].iloc[0] == False

def test_stuck_sensor_detected():
    """6+ identical readings flag STUCK."""
    df = pd.DataFrame([
        {"station_id": "S1", "ts": f"2024-01-01 {i:02d}:00", "temp_c": 25.0, "rh_pct": 50, "pressure_hpa": 1013, "dew_point_c": 15.0}
        for i in range(7)
    ])
    res = apply_rules(df)
    assert res["rule_STUCK_temp_c"].iloc[-1] == True

def test_stuck_rh_at_100_not_flagged():
    """RH=100% is weather, not stuck."""
    df = pd.DataFrame([
        {"station_id": "S1", "ts": f"2024-01-01 {i:02d}:00", "temp_c": 25.0, "rh_pct": 100.0, "pressure_hpa": 1013, "dew_point_c": 25.0}
        for i in range(7)
    ])
    res = apply_rules(df)
    assert res["rule_STUCK_rh_pct"].iloc[-1] == False

def test_step_check_flags_sudden_jump():
    """15C temp jump flags STEP when compared against a calm baseline."""
    df = pd.DataFrame([
        {"station_id": "S1", "ts": f"2024-01-01 {i:02d}:00", "temp_c": 20.0 + 0.1 * i, "rh_pct": 50, "pressure_hpa": 1013, "dew_point_c": 15.0}
        for i in range(10)
    ] + [
        {"station_id": "S1", "ts": "2024-01-01 10:00", "temp_c": 36.0, "rh_pct": 50, "pressure_hpa": 1013, "dew_point_c": 15.0}
    ])
    res = apply_rules(df)
    assert res["rule_STEP_temp_c"].iloc[-1] == True

def test_buddy_check_flags_outlier():
    """station far from neighbours flags BUDDY."""
    df = pd.DataFrame([{"station_id": "S1", "ts": "2024-01-01", "temp_c": 25.0, "rh_pct": 50, "pressure_hpa": 1013, "dew_point_c": 15.0, "nz_temp_c": 9.0}])
    res = apply_rules(df)
    assert res["rule_BUDDY_temp_c"].iloc[0] == True

def test_physics_check_flags_dewpoint_above_temp():
    """dew_point > temp flags PHYSICS."""
    df = pd.DataFrame([{"station_id": "S1", "ts": "2024-01-01", "temp_c": 25.0, "rh_pct": 95, "pressure_hpa": 1013, "dew_point_c": 26.0}])
    res = apply_rules(df)
    assert res["rule_PHYSICS_dewpoint"].iloc[0] == True

def test_dead_check_flags_all_missing():
    """all NaN flags DEAD."""
    df = pd.DataFrame([{"station_id": "S1", "ts": "2024-01-01", "temp_c": np.nan, "rh_pct": np.nan, "pressure_hpa": np.nan, "dew_point_c": np.nan}])
    res = apply_rules(df)
    assert res["rule_DEAD_missing"].iloc[0] == True

def test_gap_check_single_missing():
    """one param missing flags GAP when station normally reports it (cov > 0.5)."""
    df = pd.DataFrame([
        {"station_id": "S1", "ts": "2024-01-01", "temp_c": 25.0, "rh_pct": 50, "pressure_hpa": np.nan, "dew_point_c": 15.0},
        {"station_id": "S1", "ts": "2024-01-02", "temp_c": 25.0, "rh_pct": 50, "pressure_hpa": 1013, "dew_point_c": 15.0},
        {"station_id": "S1", "ts": "2024-01-03", "temp_c": 25.0, "rh_pct": 50, "pressure_hpa": 1012, "dew_point_c": 15.0},
    ])
    res = apply_rules(df)
    assert res["rule_GAP_pressure_hpa"].iloc[0] == True

def test_climatology_residuals_shape(sample_observations):
    """output has z_ columns."""
    res = climatology_residuals(sample_observations)
    assert "z_temp_c" in res.columns
    assert "z_rh_pct" in res.columns

def test_describe_returns_string():
    """describe() always returns a non-empty string for flagged rows."""
    row = {"rule_RANGE_temp_c": True, "temp_c": 60.0}
    desc = describe(row)
    assert isinstance(desc, str)
    assert len(desc) > 0
