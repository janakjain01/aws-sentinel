import pytest
import pandas as pd
from diagnose import classify, classify_row, recommended_action, degradation

def test_classify_dead():
    df = pd.DataFrame([{"rule_DEAD_missing": True}])
    res = classify(df)
    assert res.iloc[0] == "DEAD"

def test_classify_stuck():
    df = pd.DataFrame([{"rule_STUCK_temp_c": True}])
    res = classify(df)
    assert res.iloc[0] == "STUCK"

def test_classify_spike():
    df = pd.DataFrame([{"rule_STEP_temp_c": True}])
    res = classify(df)
    assert res.iloc[0] == "SPIKE"

def test_classify_drift():
    df = pd.DataFrame([{"rule_DRIFT_temp_c": True}])
    res = classify(df)
    assert res.iloc[0] == "DRIFT"

def test_classify_priority_order():
    df = pd.DataFrame([{"rule_DEAD_missing": True, "rule_STUCK_temp_c": True}])
    res = classify(df)
    assert res.iloc[0] == "DEAD"

def test_recommended_action_returns_string():
    cls_series = pd.Series(["DEAD", "STUCK", "UNKNOWN"])
    res = recommended_action(cls_series)
    assert all(isinstance(a, str) for a in res)

def test_classify_row_matches_classify():
    df = pd.DataFrame([{"rule_DEAD_missing": True, "rule_STUCK_temp_c": True}])
    res_df = classify(df).iloc[0]
    res_row = classify_row({"DEAD_missing": True, "STUCK_temp_c": True})
    assert res_df == res_row

def test_degradation_empty_input():
    df = pd.DataFrame(columns=["station_id", "ts", "nz_temp_c"])
    res = degradation(df)
    assert len(res) == 0
