import pytest
import pandas as pd
from baselines import build, apply_to

def test_build_produces_expected_columns(sample_observations):
    res = build(sample_observations, min_n=1)
    assert "station_id" in res.columns
    assert "param" in res.columns
    assert "month" in res.columns
    assert "hour" in res.columns
    assert "median" in res.columns
    assert "mad" in res.columns

def test_mad_floor(sample_observations):
    res = build(sample_observations, min_n=1)
    assert (res["mad"] >= 0.3).all()

def test_apply_to_adds_z_columns(sample_observations):
    base = build(sample_observations, min_n=1)
    res = apply_to(sample_observations, base)
    assert "z_temp_c" in res.columns
    assert "z_rh_pct" in res.columns
    assert "z_pressure_hpa" in res.columns
