"""Day 2-3: inject faults, detect them, score the result, export for the UI."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np, pandas as pd, sqlite3
import db, faults, detect

ROOT = os.path.join(os.path.dirname(__file__), "..")
DB = os.path.join(ROOT, "data", "aws.db")
OUT = os.path.join(ROOT, "data")

t0 = time.time()
con = sqlite3.connect(DB)
stations = pd.read_sql_query("SELECT * FROM stations", con)
obs = pd.read_sql_query("SELECT * FROM observations ORDER BY station_id, ts", con)
con.close()
obs["ts"] = pd.to_datetime(obs["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
print(f"loaded {len(obs):,} clean rows, {len(stations)} stations  [{time.time()-t0:.1f}s]")

# ---------------------------------------------------------------- inject
rng = np.random.default_rng(7)
faulty_parts, label_parts = [], []
for sid, g in obs.groupby("station_id", sort=True):
    f, lab = faults.inject(g, rng, n_events=int(rng.integers(3, 7)))
    faulty_parts.append(f); label_parts.append(lab)
faulty = pd.concat(faulty_parts, ignore_index=True)
labels = pd.concat(label_parts, ignore_index=True)
print(f"injected {len(labels)} fault events across {labels.station_id.nunique()} stations")
print(labels.fault_type.value_counts().to_string())

y_true, true_type = faults.point_labels(faulty, labels)
print(f"corrupted points: {y_true.sum():,} of {len(faulty):,} ({100*y_true.mean():.2f}%)  [{time.time()-t0:.1f}s]")

# ---------------------------------------------------------------- detect
faulty = faulty.merge(stations[["station_id", "elevation_m", "lat", "lon", "name", "state"]],
                      on="station_id", how="left")
d = detect.climatology_residuals(faulty)
print(f"climatology residuals done  [{time.time()-t0:.1f}s]")
d = detect.neighbour_residuals(d, stations, k=5)
print(f"neighbour residuals done  [{time.time()-t0:.1f}s]")
d = detect.ml_features(d)
d = detect.apply_rules(d)
print(f"rules done  [{time.time()-t0:.1f}s]")
d["iso_score"] = detect.isolation_scores(d)
print(f"isolation forest done  [{time.time()-t0:.1f}s]")

iso_thr = d.groupby("station_id")["iso_score"].transform(lambda s: s.quantile(0.995))
d["flag_rule"] = d["rule_count"] > 0
d["flag_ml"] = d["iso_score"] > iso_thr
d["flagged"] = d["flag_rule"] | d["flag_ml"]

# ---------------------------------------------------------------- score
def prf(yt, yp):
    tp = int((yt & yp).sum()); fp = int((~yt & yp).sum()); fn = int((yt & ~yp).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4), recall=round(r, 4), f1=round(f, 4))

results = {
    "rules_only":   prf(y_true, d["flag_rule"]),
    "ml_only":      prf(y_true, d["flag_ml"]),
    "combined":     prf(y_true, d["flagged"]),
}
print("\n=== POINT-LEVEL DETECTION ===")
for k, v in results.items():
    print(f"  {k:12s} P={v['precision']:.3f}  R={v['recall']:.3f}  F1={v['f1']:.3f}   (tp={v['tp']:,} fp={v['fp']:,} fn={v['fn']:,})")

print("\n=== RECALL BY FAULT TYPE ===")
by_type = {}
for ft in faults.FAULT_TYPES:
    sel = true_type == ft
    if sel.sum() == 0: continue
    r = float((d.loc[sel, "flagged"]).mean())
    by_type[ft] = dict(points=int(sel.sum()), recall=round(r, 4))
    print(f"  {ft:14s} n={sel.sum():6,}  recall={r:.3f}")

print("\n=== EVENT-LEVEL DETECTION (event counts as caught if any point flagged) ===")
ev_rows = []
for r in labels.itertuples():
    sel = (d["station_id"] == r.station_id) & (d["ts"] >= r.start_ts) & (d["ts"] <= r.end_ts)
    caught = bool(d.loc[sel, "flagged"].any())
    ev_rows.append(dict(fault_type=r.fault_type, caught=caught))
ev = pd.DataFrame(ev_rows)
ev_summary = ev.groupby("fault_type")["caught"].agg(["sum", "count"])
ev_summary["rate"] = (ev_summary["sum"] / ev_summary["count"]).round(3)
print(ev_summary.to_string())
print(f"\n  OVERALL EVENT DETECTION: {ev.caught.sum()}/{len(ev)} = {ev.caught.mean():.1%}")

d.to_pickle(os.path.join(OUT, "detected.pkl"))
labels.to_pickle(os.path.join(OUT, "labels.pkl"))
json.dump({"point_level": results, "by_fault_type": by_type,
           "event_level": {"caught": int(ev.caught.sum()), "total": int(len(ev)),
                           "rate": round(float(ev.caught.mean()), 4)}},
          open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
print(f"\ndone in {time.time()-t0:.1f}s")
