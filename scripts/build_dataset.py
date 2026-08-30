"""Day 1: build the clean baseline dataset and load it into SQLite."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from stations import station_records
from synth import generate_station, synoptic_field
import db

OUT_DB = os.path.join(os.path.dirname(__file__), "..", "data", "aws.db")


def main():
    ap = argparse.ArgumentParser(description="Generate the station network and its readings.")
    ap.add_argument("--quick", action="store_true",
                    help="52 stations and 6 months instead of 156 and a year (~4x faster)")
    a = ap.parse_args()
    START = "2026-02-01" if a.quick else "2025-08-01"
    END = "2026-08-01"

    t0 = time.time()
    stations = list(station_records(satellites_per_anchor=0 if a.quick else 2)) \
        if a.quick else list(station_records())
    sdf = pd.DataFrame(stations)
    n_hours = len(pd.date_range(START, END, freq="h", inclusive="left"))
    field = synoptic_field(stations, n_hours)
    print(f"built shared synoptic field for {len(stations)} stations")

    if os.path.exists(OUT_DB):
        os.remove(OUT_DB)
    con = db.connect(OUT_DB)
    db.init(con)
    db.write_stations(con, sdf)

    total = 0
    for i, st in enumerate(stations):
        obs = generate_station(st, START, END, seed=1000 + i, synoptic=field[st["station_id"]])
        db.write_observations(con, obs)
        total += len(obs)
        if (i + 1) % 40 == 0:
            print(f"  {i+1:3d}/{len(stations)} stations, {total:,} rows")
    con.commit()

    print(f"\n{len(stations)} stations, {total:,} observations")
    print(f"{START} to {END} hourly")
    print(f"DB: {os.path.getsize(OUT_DB)/1e6:.1f} MB  built in {time.time()-t0:.1f}s")
    con.close()


if __name__ == "__main__":
    main()
