"""Climatological baselines, computed once from history and stored.

A live service cannot recompute "the median for this station, this month, this
hour" from a short window -- there is not enough of the window in any one bucket.
Real systems keep a baseline table and refresh it periodically. This module
builds that table and reads it back.
"""
import numpy as np
import pandas as pd

# SIH26073 permits ONLY these three: "using only the following parameters:
# Temperature (degC), Atmospheric Pressure (hPa), Relative Humidity (%)".
# Dew point is DERIVED from temperature and humidity, not an extra input --
# it is the multivariate consistency check the statement asks for.
PARAMS = ["temp_c", "rh_pct", "pressure_hpa"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS baselines (
    station_id TEXT NOT NULL,
    param      TEXT NOT NULL,
    month      INTEGER NOT NULL,
    hour       INTEGER NOT NULL,
    median     REAL,
    mad        REAL,
    n          INTEGER,
    PRIMARY KEY (station_id, param, month, hour)
);
"""


def build(obs, min_n=8):
    """Robust median and MAD per (station, param, month, hour)."""
    df = obs.copy()
    ts = pd.to_datetime(df["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
    df["month"] = ts.dt.month
    df["hour"] = ts.dt.hour
    out = []
    for p in PARAMS:
        g = df.groupby(["station_id", "month", "hour"])[p]
        agg = g.agg(median="median",
                    mad=lambda s: 1.4826 * (s - s.median()).abs().median(),
                    n="count").reset_index()
        agg["param"] = p
        out.append(agg)
    base = pd.concat(out, ignore_index=True)
    # a degenerate scale would make every reading look infinitely anomalous
    fallback = base.groupby("param")["mad"].transform("median")
    base["mad"] = base["mad"].replace(0, np.nan).fillna(fallback).clip(lower=0.3)
    base.loc[base["n"] < min_n, "mad"] = base["mad"] * 1.5   # widen thin buckets
    return base[["station_id", "param", "month", "hour", "median", "mad", "n"]]


def save(con, base):
    con.executescript(SCHEMA)
    con.execute("DELETE FROM baselines")
    base.to_sql("baselines", con, if_exists="append", index=False)
    con.commit()


def load(con):
    return pd.read_sql_query("SELECT * FROM baselines", con)


def apply_to(df, base):
    """Attach z_<param> columns to df using the stored baseline."""
    out = df.copy()
    ts = pd.to_datetime(out["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
    out["_month"] = ts.dt.month
    out["_hour"] = ts.dt.hour
    for p in PARAMS:
        b = base[base["param"] == p][["station_id", "month", "hour", "median", "mad"]]
        b = b.rename(columns={"month": "_month", "hour": "_hour",
                              "median": "_med", "mad": "_mad"})
        out = out.merge(b, on=["station_id", "_month", "_hour"], how="left")
        out[f"z_{p}"] = (out[p] - out["_med"]) / out["_mad"].clip(lower=0.3)
        out = out.drop(columns=["_med", "_mad"])
    return out.drop(columns=["_month", "_hour"])
