"""Physically consistent synthetic AWS data for an Indian station network.

WHY THIS EXISTS
---------------
1. Ground truth. To measure detection accuracy we must know exactly where every
   fault is. Real archives contain unlabelled faults, so they cannot serve as a
   clean baseline. We generate a known-clean series, inject known faults, and
   score against that.
2. Availability. It unblocks development while real station data is sourced.
   The pipeline reads the same schema either way.

WHAT MAKES IT CONSISTENT
------------------------
Dew point is DERIVED from temperature and RH via the Magnus formula -- never
generated independently. Station pressure is derived from elevation via the
barometric equation. Rain is generated first, then used to push RH up and
temperature down. The clean series therefore satisfies every physical
constraint the rule engine tests for, by construction.

CALIBRATION
-----------
The annual temperature cycle uses a 12-point monthly climatological SHAPE
(interpolated to hourly), not a single cosine -- India's cycle is asymmetric,
peaking in May with a monsoon dip and a January minimum, which one harmonic
cannot reproduce. Annual amplitude is a linear function of latitude fitted to
Chennai / Delhi / Leh normals. Rainfall is scaled to per-zone annual normals.
"""
import numpy as np
import pandas as pd

from physics import dew_point_from_rh, expected_station_pressure

# Mid-month day-of-year control points for the annual shape.
_MID_MONTH = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)

# Normalised monthly temperature deviation (units of annual amplitude).
# Plains/peninsula: peaks in May, dips through the monsoon, minimum in January.
_SHAPE_PLAINS = np.array([-1.00, -0.72, -0.22, 0.34, 0.73, 0.78, 0.55, 0.45, 0.39, 0.07, -0.45, -0.88])
# High Himalaya / Ladakh: peaks in July, minimum in January.
_SHAPE_MONTANE = np.array([-1.00, -0.85, -0.38, 0.08, 0.38, 0.69, 0.92, 0.85, 0.54, 0.00, -0.46, -0.77])

# zone -> diurnal amplitude, RH base, wind base (m/s), synoptic sigma, annual rain (mm)
ZONE = {
    "arid":              dict(diurnal=14.0, rh=33.0, wind=3.0, synoptic=2.4, rain=280,  t_off=+1.5),
    "semi_arid":         dict(diurnal=12.5, rh=44.0, wind=2.5, synoptic=2.2, rain=680,  t_off=+0.5),
    "tropical_wet_dry":  dict(diurnal=11.0, rh=55.0, wind=2.5, synoptic=1.9, rain=1150, t_off=+0.0),
    "tropical_savanna":  dict(diurnal=10.0, rh=60.0, wind=2.8, synoptic=1.7, rain=950,  t_off=+0.0),
    "tropical_humid":    dict(diurnal=8.0,  rh=70.0, wind=2.5, synoptic=1.5, rain=1600, t_off=+0.0),
    "coastal_humid":     dict(diurnal=6.0,  rh=76.0, wind=3.5, synoptic=1.1, rain=2300, t_off=+0.0),
    "humid_subtropical": dict(diurnal=11.0, rh=58.0, wind=2.2, synoptic=2.1, rain=1150, t_off=+0.0),
    "montane":           dict(diurnal=9.5,  rh=64.0, wind=2.5, synoptic=2.4, rain=1300, t_off=+0.0),
    "montane_wet":       dict(diurnal=7.0,  rh=88.0, wind=3.0, synoptic=2.0, rain=9500, t_off=+0.0),
    "cold_desert":       dict(diurnal=14.5, rh=30.0, wind=3.5, synoptic=2.6, rain=115,  t_off=+2.0),
}

_MONTANE_ZONES = {"montane", "montane_wet", "cold_desert"}
_MARITIME_ZONES = {"coastal_humid", "tropical_humid"}
_CONTINENTAL_ZONES = {"arid", "cold_desert"}


def _annual_shape(doy, montane):
    """Periodic interpolation of the monthly climatological shape to day-of-year."""
    shape = _SHAPE_MONTANE if montane else _SHAPE_PLAINS
    # wrap one control point either side so December flows into January
    x = np.concatenate(([_MID_MONTH[-1] - 365.25], _MID_MONTH, [_MID_MONTH[0] + 365.25]))
    y = np.concatenate(([shape[-1]], shape, [shape[0]]))
    return np.interp(doy, x, y)


def _annual_amplitude(lat, zone):
    """Max monthly deviation from the annual mean, degC.
    Linear in latitude, fitted to Chennai (~3.8), Delhi (~10.8), Leh (~13.0)."""
    amp = 0.451 * lat - 2.09
    if zone in _CONTINENTAL_ZONES:
        amp += 1.5
    if zone in _MARITIME_ZONES:
        amp -= 2.0
    return max(1.5, amp)


def _ar1(n, rho, sigma, rng):
    """First-order autoregressive noise: weather-scale persistence, not white noise."""
    out = np.empty(n)
    out[0] = rng.normal(0, sigma)
    innov = rng.normal(0, sigma * np.sqrt(1 - rho**2), n)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + innov[i]
    return out


def _rain_series(doy, z, rng, lat, zone, syn=None):
    """Wet/dry Markov chain under a monsoon envelope, rescaled to the zone's
    annual rainfall normal so totals are realistic rather than arbitrary."""
    n = len(doy)
    # South-west monsoon: onset Jun, withdrawal Sep. Southern coasts peak earlier.
    centre = 185.0 if (zone == "coastal_humid" and lat < 20) else 200.0
    env = np.exp(-0.5 * ((doy - centre) / 33.0) ** 2)
    # north-east monsoon for the deep-south east coast (Oct-Dec)
    if lat < 16:
        env = env + 0.55 * np.exp(-0.5 * ((doy - 305) / 22.0) ** 2)
    # a little non-monsoon rain everywhere (western disturbances, thunderstorms)
    p_wet = np.clip(0.006 + 0.16 * env, 0.0, 0.55)
    if syn is not None:
        # Rain systems are regional. Tie wet-hour probability to the shared
        # synoptic field (cool, cloudy phases rain) so neighbouring stations get
        # wet together -- otherwise independent rain alone decorrelates them.
        p_wet = np.clip(p_wet * np.exp(-0.9 * np.asarray(syn)[:len(p_wet)]), 0.0, 0.8)

    wet = np.zeros(n, dtype=bool)
    state = False
    for i in range(n):
        p = 0.55 if state else p_wet[i]          # rain is sticky but events end
        state = rng.random() < p
        wet[i] = state

    amount = np.where(wet, rng.gamma(shape=0.75, scale=2.0, size=n), 0.0)
    total = amount.sum()
    if total > 0:
        target = z["rain"] * rng.uniform(0.85, 1.15)   # station-to-station spread
        amount = amount * (target / total)
    return np.round(amount, 1), wet


def synoptic_field(stations, n_hours, seed=99, n_centres=14, length_km=450.0):
    """Spatially correlated synoptic noise.

    Generating each station's weather independently would be fatal here: the
    neighbour comparison only works because nearby stations genuinely share
    weather systems. We draw a small number of regional AR(1) series and give
    each station a distance-weighted blend of them, plus a small purely local
    component. Two stations 60 km apart then move together; two 900 km apart do
    not -- which is exactly the structure a buddy check exploits.
    """
    rng = np.random.default_rng(seed)
    lat = np.array([s["lat"] for s in stations])
    lon = np.array([s["lon"] for s in stations])
    # scatter the regional centres over the occupied domain
    ci = rng.choice(len(stations), size=min(n_centres, len(stations)), replace=False)
    clat, clon = lat[ci], lon[ci]
    d = 111.0 * np.sqrt((lat[:, None] - clat[None, :]) ** 2
                        + ((lon[:, None] - clon[None, :])
                           * np.cos(np.radians(lat[:, None]))) ** 2)
    w = np.exp(-(d / length_km) ** 2)
    w = w / w.sum(axis=1, keepdims=True)

    centres = np.stack([_ar1(n_hours, 0.985, 1.0, rng) for _ in range(len(ci))], axis=1)
    regional = w @ centres.T                       # (n_stations, n_hours)
    local = np.stack([_ar1(n_hours, 0.985, 1.0, rng) for _ in range(len(stations))])
    field = 0.97 * regional + 0.18 * local          # overwhelmingly shared
    return {s["station_id"]: field[i] for i, s in enumerate(stations)}


def generate_station(station, start="2025-08-01", end="2026-08-01", seed=0, synoptic=None):
    """Return an hourly DataFrame of clean observations for one station."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h", inclusive="left", tz="Asia/Kolkata")
    n = len(idx)
    doy = idx.dayofyear.to_numpy().astype(float)
    hour = idx.hour.to_numpy().astype(float)

    zone = station["climate_zone"]
    z = ZONE[zone]
    lat, elev = station["lat"], station["elevation_m"]

    # --- annual + diurnal temperature structure -------------------------------
    t_mean = 29.0 - 0.0055 * elev - 0.25 * (lat - 12.0) + z["t_off"]
    annual = _annual_amplitude(lat, zone) * _annual_shape(doy, zone in _MONTANE_ZONES)

    if synoptic is None:
        syn = _ar1(n, 0.985, z["synoptic"], rng)
    else:
        syn = np.asarray(synoptic)[:n] * z["synoptic"]
    rain, wet = _rain_series(doy, z, rng, lat, zone,
                             syn=None if synoptic is None else np.asarray(synoptic)[:n])
    # monsoon cloud cover damps the diurnal swing; active rain damps it further
    sw_env = np.clip(np.exp(-0.5 * ((doy - 200) / 33.0) ** 2), 0, 1)
    diurnal_amp = z["diurnal"] * (1.0 - 0.40 * sw_env) * np.where(wet, 0.55, 1.0)
    diurnal = diurnal_amp * 0.5 * np.cos(2 * np.pi * (hour - 15.0) / 24.0)  # min ~05:30, max ~15:00

    temp = t_mean + annual + diurnal + syn - 2.2 * wet + rng.normal(0, 0.25, n)

    # --- relative humidity ----------------------------------------------------
    rh = z["rh"] + 20.0 * sw_env - 1.9 * diurnal + 15.0 * wet + _ar1(n, 0.97, 5.0, rng)
    rh = np.clip(rh, 6.0, 100.0)
    # An hour with measurable rain cannot be dry air. Enforcing this in the
    # GENERATOR (rather than loosening the rule that checks it) keeps the clean
    # baseline physically valid, which is the whole point of the baseline.
    # A hard floor of exactly 70.0 made every long rain spell look like a frozen
    # sensor to the flatline check. The floor has to be humid but not constant.
    rh = np.where(wet, np.maximum(rh, 68.0 + rng.uniform(0.0, 9.0, n)), rh)

    # --- derived, never independent ------------------------------------------
    dew = dew_point_from_rh(temp, rh)

    # --- pressure -------------------------------------------------------------
    p_base = float(expected_station_pressure(elev))
    p_annual = 5.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)      # winter high
    p_tide = 1.1 * np.sin(2 * np.pi * (hour - 4.0) / 12.0)        # semidiurnal tide
    pres = p_base + p_annual + p_tide + _ar1(n, 0.99, 2.0, rng) + rng.normal(0, 0.15, n)

    # --- wind -----------------------------------------------------------------
    w_diurnal = 1.0 + 0.45 * np.cos(2 * np.pi * (hour - 15.0) / 24.0)
    ws = z["wind"] * w_diurnal * (1.0 + 0.5 * sw_env)
    ws = np.clip(ws * rng.gamma(shape=4.0, scale=0.25, size=n) + 0.6 * wet, 0.0, None)
    base_dir = np.where(sw_env > 0.35, 225.0, 45.0)               # SW monsoon / NE winter
    wd = np.round((base_dir + rng.normal(0, 28, n)), 1) % 360.0

    # --- housekeeping ---------------------------------------------------------
    solar = np.clip(np.cos(2 * np.pi * (hour - 12.5) / 24.0), 0, None)
    batt = 12.35 + 0.45 * solar - 0.15 * wet + rng.normal(0, 0.03, n)

    return pd.DataFrame({
        "station_id": station["station_id"],
        "ts": idx,
        "temp_c": np.round(temp, 2),
        "rh_pct": np.round(rh, 1),
        "dew_point_c": np.round(dew, 2),
        "pressure_hpa": np.round(pres, 2),
        "wind_speed_ms": np.round(ws, 2),
        "wind_dir_deg": np.round(wd, 1),
        "rain_mm": rain,
        "battery_v": np.round(batt, 2),
    })
