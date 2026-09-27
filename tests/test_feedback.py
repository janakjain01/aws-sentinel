import pytest
import sqlite3
import pandas as pd
from feedback import record, load_trust, apply_trust, THRESHOLD_MIN, THRESHOLD_MAX, MUTE_AFTER

def test_record_confirmed(db_connection):
    res = record(db_connection, "S1", "2024-01-01 10:00:00", "confirmed")
    assert res["n_confirmed"] == 1
    assert res["n_rejected"] == 0

def test_record_rejected(db_connection):
    res = record(db_connection, "S1", "2024-01-01 10:00:00", "rejected")
    assert res["n_confirmed"] == 0
    assert res["n_rejected"] == 1

def test_invalid_verdict_raises(db_connection):
    with pytest.raises(ValueError):
        record(db_connection, "S1", "2024-01-01 10:00:00", "maybe")

def test_threshold_adaptation(db_connection):
    res1 = record(db_connection, "S1", "2024-01-01 10:00:00", "rejected")
    res2 = record(db_connection, "S1", "2024-01-01 11:00:00", "rejected")
    assert res2["threshold"] > res1["threshold"]

def test_threshold_bounds(db_connection):
    for i in range(50):
        res = record(db_connection, "S1", f"2024-01-01 {i:02d}:00:00", "rejected")
    assert res["threshold"] <= THRESHOLD_MAX
    
    for i in range(50):
        res = record(db_connection, "S2", f"2024-01-01 {i:02d}:00:00", "confirmed")
    assert res["threshold"] >= THRESHOLD_MIN

def test_rule_muting(db_connection):
    for i in range(MUTE_AFTER):
        res = record(db_connection, "S1", f"2024-01-01 {i:02d}:00:00", "rejected", rules="rule_DRIFT_temp_c")
    assert "rule_DRIFT_temp_c" in res["muted_rules"]
