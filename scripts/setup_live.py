"""One command to make the service runnable: faults, baselines, model, clock.

Run scripts/build_dataset.py first -- this consumes its output.
"""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, sqlite3
import db, faults, baselines as bl, model as mdl, detect

ROOT = os.path.join(os.path.dirname(__file__), "..")
DB = os.path.join(ROOT, "data", "aws.db")
WARMUP_DAYS = 60          # history already "arrived" when the service starts

t0 = time.time()
con = db.connect(DB); db.init_live(con)
stations = pd.read_sql_query("SELECT * FROM stations", con)
clean = pd.read_sql_query("SELECT * FROM observations ORDER BY station_id, ts", con)
clean["ts"] = pd.to_datetime(clean["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
print(f"clean history: {len(clean):,} readings, {len(stations)} stations  [{time.time()-t0:.0f}s]")

# ---- 1. break it, and remember exactly how ----------------------------------
rng = np.random.default_rng(7)
parts, labs = [], []
for sid, g in clean.groupby("station_id", sort=True):
    f, lab = faults.inject(g, rng, n_events=int(rng.integers(3, 7)))
    parts.append(f); labs.append(lab)
source = pd.concat(parts, ignore_index=True)
labels = pd.concat(labs, ignore_index=True)
print(f"injected {len(labels)} fault events  [{time.time()-t0:.0f}s]")

con.execute("DELETE FROM source_readings"); con.execute("DELETE FROM fault_labels")
out = source.copy(); out["ts"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
out.to_sql("source_readings", con, if_exists="append", index=False)
lab = labels.copy()
for c in ("start_ts", "end_ts"):
    lab[c] = pd.to_datetime(lab[c]).dt.strftime("%Y-%m-%d %H:%M:%S%z")
lab.to_sql("fault_labels", con, if_exists="append", index=False)

# ---- 2. baselines, built from the SAME data the service will screen ----------
# Not from the clean series: a real archive contains unlabelled faults too.
# Median and MAD are chosen precisely so that this is safe.
base = bl.build(source)
bl.save(con, base)
print(f"baselines: {len(base):,} (station, param, month, hour) buckets  [{time.time()-t0:.0f}s]")

# ---- 3. train the severity model on features from the full history ----------
det_path = os.path.join(ROOT, "data", "detected.pkl")
if os.path.exists(det_path):
    d = pd.read_pickle(det_path)
    y, _ = faults.point_labels(d, pd.read_pickle(os.path.join(ROOT, "data", "labels.pkl")))
    sids = np.array(sorted(d["station_id"].unique()))
    r = np.random.default_rng(3); r.shuffle(sids)
    train_ids = set(sids[: int(len(sids) * 0.7)])
    clf, cols = mdl.train(d, y.to_numpy(), train_ids)
    print(f"model trained on {len(train_ids)} stations, {len(cols)} features  [{time.time()-t0:.0f}s]")
else:
    print("! data/detected.pkl not found - run scripts/run_pipeline.py to train the model")

# ---- 4. prime the clock and the arrived-so-far table -------------------------
start = source["ts"].min() + pd.Timedelta(days=WARMUP_DAYS)
con.execute("DELETE FROM live_readings")
warm = source[source["ts"] <= start].copy()
warm["ts"] = warm["ts"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
warm.to_sql("live_readings", con, if_exists="append", index=False)
db.set_meta(con, "clock", start.isoformat())
db.set_meta(con, "source_end", source["ts"].max().isoformat())
db.set_meta(con, "n_stations", len(stations))
con.commit()
print(f"clock at {start:%d %b %Y %H:%M}, {len(warm):,} readings already in  [{time.time()-t0:.0f}s]")
con.close()
print("ready - run scripts/replay.py, then serve the API")
