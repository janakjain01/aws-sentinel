import pytest
import numpy as np
from physics import dew_point_from_rh, rh_from_dew_point, expected_station_pressure, heat_index_c

def test_dew_point_at_100_rh():
    """Dew point equals temperature at 100% RH."""
    assert pytest.approx(dew_point_from_rh(25.0, 100.0), 0.1) == 25.0

def test_dew_point_decreases_with_lower_rh():
    """Dew point < temp when RH < 100."""
    dp = dew_point_from_rh(25.0, 50.0)
    assert dp < 25.0

def test_dew_point_at_zero_rh():
    """Handles edge case gracefully (clips at 1e-3)."""
    dp = dew_point_from_rh(25.0, 0.0)
    assert np.isfinite(dp)
    assert dp < 0.0

def test_rh_from_dew_point_roundtrip():
    """dew_point_from_rh and rh_from_dew_point are inverses."""
    temp = 25.0
    rh_orig = 60.0
    dp = dew_point_from_rh(temp, rh_orig)
    rh_calc = rh_from_dew_point(temp, dp)
    assert pytest.approx(rh_calc, 0.1) == rh_orig

def test_station_pressure_decreases_with_elevation():
    """Higher elevation = lower pressure."""
    p_low = expected_station_pressure(100.0)
    p_high = expected_station_pressure(1000.0)
    assert p_high < p_low

def test_station_pressure_at_sea_level():
    """Should be ~1013.25 at sea level."""
    assert pytest.approx(expected_station_pressure(0.0), 0.01) == 1013.25

def test_heat_index_above_27c():
    """Returns a value > input temp for hot and humid conditions."""
    temp, rh = 35.0, 80.0
    hi = heat_index_c(temp, rh)
    assert hi > temp

def test_heat_index_below_threshold():
    """Returns input temp unchanged for cooler temps."""
    temp, rh = 20.0, 80.0
    hi = heat_index_c(temp, rh)
    assert hi == temp
