"""Export a single self-contained HTML dashboard from the pipeline output."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd, numpy as np, sqlite3
import detect, faults

ROOT = os.path.join(os.path.dirname(__file__), "..")
d = pd.read_pickle(os.path.join(ROOT, "data", "detected.pkl"))
labels = pd.read_pickle(os.path.join(ROOT, "data", "labels.pkl"))
fm = json.load(open(os.path.join(ROOT, "data", "final_metrics.json")))
ev = fm["event_level_by_type"]
metrics = dict(
    by_fault_type={k: dict(points=v["points"], recall=ev["hybrid"][k])
                   for k, v in fm["point_recall_by_type"].items() if k in ev["hybrid"]},
    event_level=dict(total=fm["n_events"], rate=fm["event_level_overall"]["hybrid"]),
    detail=fm,
)
con = sqlite3.connect(os.path.join(ROOT, "data", "aws.db"))
stations = pd.read_sql_query("SELECT * FROM stations", con); con.close()

d["ts"] = pd.to_datetime(d["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")

# ---- "now" = the last timestamp; status is based on the trailing 24 h ----------
NOW = d["ts"].max()
WINDOW_H = 168   # a week: a maintenance crew plans on that horizon, not on one day
win = d[d["ts"] > NOW - pd.Timedelta(hours=WINDOW_H)]

rows = []
for sid, g in win.groupby("station_id"):
    nflag = int(g["flagged"].sum())
    dead = bool(g["rule_DEAD_missing"].any())
    if dead:                 status = "offline"
    elif nflag >= 12:        status = "fault"
    elif nflag >= 2:         status = "warn"
    else:                    status = "ok"
    reason = ""
    if nflag:
        r = g[g["flagged"]].iloc[-1]
        reason = detect.describe(r)
    rows.append(dict(station_id=sid, status=status, flags24=nflag, reason=reason))
health = pd.DataFrame(rows).merge(stations, on="station_id", how="right")
health["status"] = health["status"].fillna("ok")
health["flags24"] = health["flags24"].fillna(0).astype(int)
health["reason"] = health["reason"].fillna("")

# ---- alert feed: most recent flagged runs, collapsed into events ---------------
fl = d[d["flagged"]].copy()
fl["gap"] = fl.groupby("station_id")["ts"].diff().dt.total_seconds().fillna(1e9) > 7200
fl["grp"] = fl.groupby("station_id")["gap"].cumsum()
alerts = []
for (sid, _), g in fl.groupby(["station_id", "grp"]):
    r = g.iloc[len(g) // 2]
    alerts.append(dict(
        station_id=sid,
        name=str(r["name"]), state=str(r["state"]),
        start=g["ts"].min().strftime("%d %b %H:%M"),
        hours=int(len(g)),
        reason=detect.describe(r),
        severity=float(g["iso_score"].max()),
    ))
alerts = sorted(alerts, key=lambda a: a["hours"], reverse=True)[:60]

# ---- drill-down series for a handful of stations with real faults --------------
lab_by_station = labels.groupby("station_id").size().sort_values(ascending=False)
picks, seen_types = [], set()
for r in labels.sort_values("n_points", ascending=False).itertuples():
    if r.fault_type in seen_types:
        continue
    seen_types.add(r.fault_type)
    picks.append(r)
    if len(seen_types) >= 6:
        break

def _reason(w, r):
    inside = w[(w["ts"] >= r.start_ts) & (w["ts"] <= r.end_ts) & w["flagged"]]
    if len(inside) == 0:
        return ""
    # prefer a row where a named rule fired over one carried only by the model
    named = inside[inside["rule_count"] > 0]
    return detect.describe((named if len(named) else inside).iloc[0])


series = []
for r in picks:
    pcol = "temp_c" if r.param == "ALL" else r.param   # per-pick, not leaked from above
    g = d[d["station_id"] == r.station_id].sort_values("ts")
    mid = g.index[g["ts"] >= r.start_ts][0] if (g["ts"] >= r.start_ts).any() else g.index[0]
    pos = g.index.get_loc(mid)
    lo = max(0, pos - 96); hi = min(len(g), pos + max(240, r.n_points + 96))
    w = g.iloc[lo:hi]
    st = stations[stations.station_id == r.station_id].iloc[0]
    series.append(dict(
        station_id=r.station_id, name=str(st["name"]), state=str(st["state"]),
        param=pcol, fault_type=r.fault_type,
        t=[x.strftime("%d %b %H:%M") for x in w["ts"]],
        v=[None if pd.isna(x) else round(float(x), 2) for x in w[pcol]],
        flag=[bool(x) for x in w["flagged"]],
        truth=[bool((ts >= r.start_ts) and (ts <= r.end_ts)) for ts in w["ts"]],
        # explain a flagged row from INSIDE the injected window -- a flagged row
        # before it would describe a different (false) detection
        reason=_reason(w, r),
    ))

payload = dict(
    generated=NOW.strftime("%d %b %Y, %H:%M IST"),
    stations=[dict(id=r.station_id, n=r["name"], s=r["state"], lat=float(r["lat"]),
                   lon=float(r["lon"]), st=r["status"], f=int(r["flags24"]), r=r["reason"])
              for _, r in health.iterrows()],
    alerts=alerts, series=series, metrics=metrics,
    counts=health["status"].value_counts().to_dict(),
    total_obs=int(len(d)),
)
json.dump(payload, open(os.path.join(ROOT, "data", "dashboard_data.json"), "w"))
print("payload:", round(os.path.getsize(os.path.join(ROOT, "data", "dashboard_data.json"))/1024), "KB")
print("status counts:", payload["counts"])
print("alerts:", len(alerts), " series:", len(series))
