"""Load REAL station observations (NOAA ISD-Lite) into our schema.

Why ISD-Lite
------------
It is the only free, no-account, hourly source of actual Indian station
observations that carries all three parameters the problem statement permits.
Crucially it is *raw station data*, not reanalysis -- so real sensor faults are
present in it, which is the whole point. Reanalysis products are model output;
they have had the faults smoothed out already and would prove nothing.

    https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/<year>/<USAF>-<WBAN>-<year>.gz
    https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv     (station index)

Usage
-----
    python scripts/ingest_isd.py --history isd-history.csv --dir isd/2023 --year 2023

Writes data/real.db. It does NOT touch data/aws.db -- the synthetic build stays
exactly where it is, so every number already on the deck still reproduces.

What is honest to claim from the result
---------------------------------------
Real archives carry no fault labels, so this CANNOT produce a detection
accuracy. What it can produce, and what nothing synthetic can:

  * a false-alarm rate on genuine weather
  * whether the neighbour correlation our buddy check assumes actually holds
  * whether dew point ever exceeds air temperature in practice
  * missing-data episodes, which ARE real ground truth for the DEAD check
"""
import argparse, csv, glob, gzip, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
import db, physics

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCALE = 10.0
MISSING = -9999

# ISD-Lite is documented as fixed-width, but the fields are right-aligned with
# spaces, so a whitespace split is both simpler and more tolerant of the odd
# ragged line. Order is fixed by the spec.
COLS = ["year", "month", "day", "hour", "temp", "dew", "slp",
        "wind_dir", "wind_speed", "sky", "precip_1h", "precip_6h"]


def read_history(path, country):
    """Station index -> the metadata our stations table needs."""
    out = []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if r.get("CTRY", "").strip() != country:
                continue
            try:
                lat, lon = float(r["LAT"]), float(r["LON"])
                elev = float(r["ELEV(M)"])
            except (ValueError, KeyError, TypeError):
                continue                      # no position, no neighbour test
            if not (lat or lon) or abs(lat) > 90 or abs(lon) > 180:
                continue
            out.append(dict(
                usaf=r["USAF"].strip(), wban=r["WBAN"].strip(),
                name=" ".join(r["STATION NAME"].split()).title(),
                state=(r.get("STATE") or "").strip(),
                lat=lat, lon=lon, elevation_m=elev,
                begin=r.get("BEGIN", ""), end=r.get("END", "")))
    return out


def read_isd_lite(path):
    """One station-year -> hourly frame in our units, gaps left as gaps."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        df = pd.read_csv(fh, sep=r"\s+", header=None, names=COLS,
                         engine="python", comment="#")
    if df.empty:
        return df

    df = df.replace(MISSING, np.nan)
    ts = pd.to_datetime(dict(year=df.year, month=df.month, day=df.day, hour=df.hour),
                        errors="coerce", utc=True)
    out = pd.DataFrame({
        "ts": ts,
        "temp_c": df["temp"] / SCALE,
        "dew_point_c": df["dew"] / SCALE,
        "pressure_hpa": df["slp"] / SCALE,
        "wind_speed_ms": df["wind_speed"] / SCALE,
        "wind_dir_deg": df["wind_dir"],
        "rain_mm": df["precip_1h"] / SCALE,
    }).dropna(subset=["ts"])

    # Relative humidity is not in ISD; it is recovered from temperature and dew
    # point. Note this makes RH a DERIVED field here, the mirror image of our
    # synthetic build where dew point is derived from RH -- so on this data the
    # dew-point consistency rule is a genuine cross-check between two measured
    # instruments rather than an identity.
    out["rh_pct"] = physics.rh_from_dew_point(out["temp_c"], out["dew_point_c"])
    out.loc[out["rh_pct"] > 100, "rh_pct"] = 100.0      # supersaturation is the fault, not the value
    out.loc[out["rh_pct"] < 0, "rh_pct"] = np.nan

    # Real stations report irregularly. Reindex onto a strict hourly grid so a
    # missing hour is an explicit gap -- that is what the DEAD rule reads, and
    # on real data those gaps are the one piece of ground truth we actually get.
    out = (out.drop_duplicates("ts").set_index("ts").sort_index()
              .resample("1h").mean(numeric_only=True))
    out.index.name = "ts"
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", required=True, help="path to isd-history.csv")
    ap.add_argument("--dir", required=True, help="directory of <usaf>-<wban>-<year>.gz files")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--country", default="IN", help="ISD country code (default IN)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "real.db"))
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="skip stations reporting less than this share of hours")
    a = ap.parse_args()

    index = read_history(a.history, a.country)
    print(f"{len(index)} stations listed for country {a.country}")

    frames, keep = [], []
    for st in index:
        hits = glob.glob(os.path.join(a.dir, f"{st['usaf']}-{st['wban']}-{a.year}*"))
        if not hits:
            continue
        try:
            d = read_isd_lite(hits[0])
        except Exception as e:
            print(f"  ! {st['usaf']} unreadable ({e.__class__.__name__})")
            continue
        if d.empty:
            continue
        cov = d[["temp_c", "rh_pct", "pressure_hpa"]].notna().any(axis=1).mean()
        if cov < a.min_coverage:
            continue
        sid = f"{st['usaf']}-{st['wban']}"
        d.insert(0, "station_id", sid)
        frames.append(d)
        keep.append(dict(station_id=sid, name=st["name"], state=st["state"] or a.country,
                         lat=st["lat"], lon=st["lon"], elevation_m=st["elevation_m"],
                         climate_zone="observed"))

    if not frames:
        sys.exit(f"no usable station files found in {a.dir} for {a.year}")

    obs = pd.concat(frames, ignore_index=True)
    stations = pd.DataFrame(keep)

    con = db.connect(a.out)
    con.executescript(db.SCHEMA)
    con.execute("DELETE FROM observations"); con.execute("DELETE FROM stations")
    stations.to_sql("stations", con, if_exists="append", index=False)
    o = obs.copy()
    o["ts"] = o["ts"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d %H:%M:%S%z")
    for c in ("battery_v",):
        o[c] = np.nan
    cols = [d[1] for d in con.execute("PRAGMA table_info(observations)")]
    o.reindex(columns=cols).to_sql("observations", con, if_exists="append", index=False)
    con.commit()

    have = obs[["temp_c", "rh_pct", "pressure_hpa"]].notna().mean()
    print(f"\n{len(stations)} stations kept, {len(obs):,} hourly rows -> {os.path.relpath(a.out, ROOT)}")
    print(f"  span           {obs['ts'].min()}  ->  {obs['ts'].max()}")
    print(f"  present        temp {have['temp_c']:.1%}   humidity {have['rh_pct']:.1%}"
          f"   pressure {have['pressure_hpa']:.1%}")
    print("\nRead before quoting anything from this:")
    print("  * Pressure here is SEA-LEVEL pressure. The pressure-vs-elevation rule is")
    print("    therefore not meaningful on this data and should be read as disabled;")
    print("    the step, stuck, neighbour and climatology checks on pressure are fine.")
    print("  * There are no fault labels, so no recall or detection accuracy can be")
    print("    computed. Flag RATES and missing-data episodes are the honest outputs.")
    print("\nNext:  python scripts/screen_real.py")


if __name__ == "__main__":
    main()
