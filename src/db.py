"""SQLite storage. One file, no server, travels with the repo.

Production note for the architecture slide: swap this for PostgreSQL +
TimescaleDB. The schema below is already hypertable-shaped (station_id, ts).
"""
import sqlite3
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS stations (
    station_id   TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    state        TEXT,
    lat          REAL NOT NULL,
    lon          REAL NOT NULL,
    elevation_m  REAL,
    climate_zone TEXT
);

CREATE TABLE IF NOT EXISTS observations (
    station_id    TEXT NOT NULL,
    ts            TEXT NOT NULL,
    temp_c        REAL,
    rh_pct        REAL,
    dew_point_c   REAL,
    pressure_hpa  REAL,
    wind_speed_ms REAL,
    wind_dir_deg  REAL,
    rain_mm       REAL,
    battery_v     REAL,
    PRIMARY KEY (station_id, ts),
    FOREIGN KEY (station_id) REFERENCES stations(station_id)
);

CREATE INDEX IF NOT EXISTS idx_obs_ts ON observations(ts);
CREATE INDEX IF NOT EXISTS idx_obs_station_ts ON observations(station_id, ts);
"""


def connect(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


def init(con):
    con.executescript(SCHEMA)
    con.commit()


def write_stations(con, df):
    df.to_sql("stations", con, if_exists="replace", index=False)
    con.commit()


def write_observations(con, df):
    out = df.copy()
    out["ts"] = pd.to_datetime(out["ts"]).dt.strftime("%Y-%m-%d %H:%M:%S%z")
    out.to_sql("observations", con, if_exists="append", index=False)


def read_station(con, station_id):
    df = pd.read_sql_query(
        "SELECT * FROM observations WHERE station_id = ? ORDER BY ts",
        con, params=(station_id,),
    )
    df["ts"] = pd.to_datetime(df["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
    return df


LIVE_SCHEMA = """
-- what the (simulated) network will transmit, faults and all
CREATE TABLE IF NOT EXISTS source_readings (
    station_id TEXT NOT NULL, ts TEXT NOT NULL,
    temp_c REAL, rh_pct REAL, dew_point_c REAL, pressure_hpa REAL,
    wind_speed_ms REAL, wind_dir_deg REAL, rain_mm REAL, battery_v REAL,
    PRIMARY KEY (station_id, ts)
);
-- ground truth, kept only so the demo can show what it caught and what it missed
CREATE TABLE IF NOT EXISTS fault_labels (
    station_id TEXT, start_ts TEXT, end_ts TEXT, fault_type TEXT, param TEXT, n_points INTEGER
);
-- what has actually arrived so far
CREATE TABLE IF NOT EXISTS live_readings (
    station_id TEXT NOT NULL, ts TEXT NOT NULL,
    temp_c REAL, rh_pct REAL, dew_point_c REAL, pressure_hpa REAL,
    wind_speed_ms REAL, wind_dir_deg REAL, rain_mm REAL, battery_v REAL,
    PRIMARY KEY (station_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_live_ts ON live_readings(ts);

CREATE TABLE IF NOT EXISTS verdicts (
    station_id TEXT NOT NULL, ts TEXT NOT NULL,
    status TEXT, score REAL, reason TEXT, rule_count INTEGER, flagged INTEGER,
    PRIMARY KEY (station_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_verdict_flag ON verdicts(flagged);

CREATE TABLE IF NOT EXISTS station_status (
    station_id TEXT PRIMARY KEY, status TEXT, flags INTEGER,
    reason TEXT, score REAL, last_seen TEXT
);
CREATE TABLE IF NOT EXISTS episodes (
    station_id TEXT, name TEXT, state TEXT, start TEXT, end TEXT,
    hours INTEGER, reason TEXT, score REAL, status TEXT
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


def init_live(con):
    con.executescript(LIVE_SCHEMA)
    con.commit()


def set_meta(con, key, value):
    con.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                (key, str(value)))
    con.commit()


def get_meta(con, key, default=None):
    r = con.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
    return r[0] if r else default
