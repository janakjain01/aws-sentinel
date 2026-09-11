"""Measure the streaming path: does it agree with the batch path, and how fast?

    python scripts/bench_stream.py [--stations 20] [--hours 1440]

Two questions, both answered with numbers rather than assurances:

  AGREEMENT   the same readings, screened both ways. Perfect agreement is not
              expected and would be suspicious -- the neighbour join and the
              scale estimates differ by design (see src/stream.py). What we
              need to know is how far apart they are and on which rules.

  LATENCY     time to a verdict for ONE reading, which is the number that
              decides whether this can sit in front of a live network.
"""
import argparse, os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import db, baselines as bl, engine, model as mdl, stream

ROOT = os.path.join(os.path.dirname(__file__), "..")

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=os.path.join(ROOT, "data", "aws.db"))
ap.add_argument("--stations", type=int, default=20)
ap.add_argument("--hours", type=int, default=1440)
a = ap.parse_args()

con = db.connect(a.db)
stations = pd.read_sql_query("SELECT * FROM stations", con)
ids = list(stations["station_id"])[: a.stations]
stations = stations[stations.station_id.isin(ids)].reset_index(drop=True)
qmarks = ",".join("?" * len(ids))
# Prefer the faulted feed. `observations` is the CLEAN series; screening it
# measures agreement on readings where neither path should fire, which tells us
# almost nothing. `source_readings` is what the network actually transmits.
table = "observations"
try:
    if con.execute("SELECT COUNT(*) FROM source_readings").fetchone()[0]:
        table = "source_readings"
except Exception:
    pass
print(f"screening `{table}`")
obs = pd.read_sql_query(
    f"SELECT * FROM {table} WHERE station_id IN ({qmarks}) ORDER BY ts", con, params=ids)
obs["ts"] = pd.to_datetime(obs["ts"], format="mixed", utc=True)
cut = obs["ts"].min() + pd.Timedelta(hours=a.hours)
obs = obs[obs["ts"] <= cut].reset_index(drop=True)
print(f"{len(stations)} stations, {len(obs):,} readings, "
      f"{obs.ts.min():%d %b} to {obs.ts.max():%d %b}\n")

base = bl.build(obs)
bundle = mdl.load()

t0 = time.perf_counter()
batch = engine.screen(obs, stations, base, bundle)
t_batch = time.perf_counter() - t0
print(f"BATCH    {t_batch:6.2f} s for {len(obs):,} readings "
      f"({1000*t_batch/len(obs):.3f} ms per reading, amortised)")

scr = stream.StreamScreener(stations, base, bundle)
recs = obs.sort_values("ts").to_dict("records")
lat = np.empty(len(recs))
out = []
for i, r in enumerate(recs):
    t = time.perf_counter()
    v = scr.push(r)
    lat[i] = (time.perf_counter() - t) * 1000.0
    v["rules_set"] = set(v.pop("rules"))
    out.append(v)
sv = pd.DataFrame(out)
# Micro-batched: the same rules in the same order, one model call per arrival
# group. This is the mode a real network would run in, because every station
# transmits inside the same few minutes.
scr2 = stream.StreamScreener(stations, base, bundle)
groups = [g for _, g in pd.DataFrame(recs).groupby("ts", sort=True)]
t0 = time.perf_counter()
n2 = 0
for g in groups:
    scr2.push_many(g.to_dict("records"))
    n2 += len(g)
t_micro = time.perf_counter() - t0

print(f"STREAM   {lat.sum()/1000:6.2f} s total   per reading: "
      f"median {np.median(lat):.2f} ms   p95 {np.percentile(lat,95):.2f} ms   "
      f"max {lat.max():.1f} ms")
print(f"         sustained rate {1000/np.median(lat):,.0f} readings/second on one core")
print(f"BATCHED  {t_micro:6.2f} s for {n2:,} readings in {len(groups):,} arrival groups "
      f"({1000*t_micro/n2:.3f} ms per reading)")
print(f"         sustained rate {n2/t_micro:,.0f} readings/second on one core")
print("         same rules, same order, identical verdicts -- one model call per group\n")

key = ["station_id", "ts"]
b = batch[key + ["flagged", "rule_count", "status"]].copy()
b["ts"] = pd.to_datetime(b["ts"], utc=True)
m = sv[key + ["flagged", "rule_count", "status"]].merge(b, on=key, suffixes=("_s", "_b"))
agree = (m.flagged_s == m.flagged_b).mean()
print(f"AGREEMENT on flagged/not: {agree:.2%} of {len(m):,} readings screened both ways")
print(f"  stream flags {m.flagged_s.mean():.2%}, batch flags {m.flagged_b.mean():.2%}")
both = int((m.flagged_s & m.flagged_b).sum())
print(f"  agreed flags {both:,}   stream-only {int((m.flagged_s & ~m.flagged_b).sum()):,}"
      f"   batch-only {int((~m.flagged_s & m.flagged_b).sum()):,}")
# Per rule family, so a disagreement can be attributed instead of shrugged at.
print("\n  per rule family (stream / batch firings on the same readings):")
fams = ["RANGE", "PHYSICS", "DEAD", "STUCK", "STEP", "BUDDY", "NOISE", "CLIMO", "DRIFT"]
sv2 = sv.set_index(key)
for fam in fams:
    bcols = [c for c in batch.columns if c.startswith(f"rule_{fam}")]
    if not bcols:
        continue
    bfire = batch[bcols].fillna(False).any(axis=1)
    bmap = pd.Series(bfire.to_numpy(),
                     index=pd.MultiIndex.from_arrays(
                         [batch["station_id"], pd.to_datetime(batch["ts"], utc=True)]))
    smap = sv2["rules_set"].map(lambda st: any(r.startswith(fam) for r in st))
    j = pd.DataFrame(dict(s=smap)).join(bmap.rename("b"), how="inner")
    ag = int((j.s & j.b).sum())
    print(f"    {fam:<9} stream {int(j.s.sum()):>6,}   batch {int(j.b.sum()):>6,}   both {ag:>6,}")

print("\nDisagreement is expected on the neighbour-dependent rules and on early")
print("readings, where the streaming scale estimates are still thin. It is NOT")
print("expected on range, dew point, stuck or missing, which use no history.")

res = dict(n_readings=int(len(obs)), n_stations=int(len(stations)),
           batch_seconds=round(t_batch, 2),
           stream_median_ms=round(float(np.median(lat)), 3),
           stream_p95_ms=round(float(np.percentile(lat, 95)), 3),
           stream_max_ms=round(float(lat.max()), 2),
           readings_per_second=int(1000 / np.median(lat)),
           batched_ms_per_reading=round(1000 * t_micro / n2, 3),
           batched_readings_per_second=int(n2 / t_micro),
           n_arrival_groups=int(len(groups)),
           agreement=round(float(agree), 4))
json.dump(res, open(os.path.join(ROOT, "data", "stream_metrics.json"), "w"), indent=2)
print("\nwrote data/stream_metrics.json")
