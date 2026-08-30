"""Meteorological relationships used both to GENERATE consistent data and to
CHECK it. Keeping them in one module is deliberate: the rule engine and the
generator agree on the physics, so any inconsistency in the final dataset is
there because we injected it, not because of a modelling accident.

Magnus-Tetens coefficients follow the WMO-recommended form
(Alduchov & Eskridge 1996): a = 17.625, b = 243.04 degC.
"""
import numpy as np

A_MAGNUS = 17.625
B_MAGNUS = 243.04


def dew_point_from_rh(temp_c, rh_pct):
    """Dew point (degC) from air temperature and relative humidity."""
    rh = np.clip(np.asarray(rh_pct, dtype=float), 1e-3, 100.0)
    t = np.asarray(temp_c, dtype=float)
    alpha = np.log(rh / 100.0) + (A_MAGNUS * t) / (B_MAGNUS + t)
    return (B_MAGNUS * alpha) / (A_MAGNUS - alpha)


def rh_from_dew_point(temp_c, dew_c):
    """Relative humidity (%) from air temperature and dew point."""
    t = np.asarray(temp_c, dtype=float)
    d = np.asarray(dew_c, dtype=float)
    num = np.exp((A_MAGNUS * d) / (B_MAGNUS + d))
    den = np.exp((A_MAGNUS * t) / (B_MAGNUS + t))
    return 100.0 * num / den


def sea_level_pressure_to_station(slp_hpa, elevation_m):
    """Barometric reduction: expected station pressure at a given elevation."""
    return np.asarray(slp_hpa, dtype=float) * (
        1.0 - 2.25577e-5 * np.asarray(elevation_m, dtype=float)
    ) ** 5.25588


def expected_station_pressure(elevation_m):
    """Standard-atmosphere station pressure (hPa) for an elevation."""
    return sea_level_pressure_to_station(1013.25, elevation_m)


def heat_index_c(temp_c, rh_pct):
    """NWS heat index (apparent temperature), degC. Valid roughly above 27 degC."""
    t = np.asarray(temp_c, dtype=float) * 9.0 / 5.0 + 32.0  # to Fahrenheit
    r = np.asarray(rh_pct, dtype=float)
    hi = (
        -42.379 + 2.04901523 * t + 10.14333127 * r
        - 0.22475541 * t * r - 6.83783e-3 * t**2 - 5.481717e-2 * r**2
        + 1.22874e-3 * t**2 * r + 8.5282e-4 * t * r**2 - 1.99e-6 * t**2 * r**2
    )
    hi = np.where(t < 80.0, t, hi)  # formula only valid in the hot regime
    return (hi - 32.0) * 5.0 / 9.0
