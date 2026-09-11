"""All data access for the service, in one place, so the FastAPI app and the
dependency-free fallback server can never drift apart."""
import json
import os
import sqlite3

ROOT = os.path.join(os.path.dirname(__file__), "..")
DB = os.path.join(ROOT, "data", "aws.db")


def connect():
    con = sqlite3.connect(DB, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def _rows(con, sql, params=()):
    return [dict(r) for r in con.execute(sql, params).fetchall()]


def readiness(con):
    """How much history each station has, and which tests that unlocks.

    Read straight from what has actually arrived, so a station commissioned
    mid-run reports honestly rather than inheriting the network's age.
    """
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    import coldstart
    rows = _rows(con, """
        SELECT l.station_id, s.name,
               MIN(l.ts) AS first_ts, MAX(l.ts) AS last_ts, COUNT(*) AS n
        FROM live_readings l LEFT JOIN stations s ON s.station_id = l.station_id
        GROUP BY l.station_id ORDER BY first_ts DESC""")
    import pandas as pd
    out = []
    for r in rows:
        first = pd.to_datetime(r["first_ts"], format="mixed", utc=True)
        last = pd.to_datetime(r["last_ts"], format="mixed", utc=True)
        h = (last - first).total_seconds() / 3600.0
        live = [f for f, n in coldstart.NEEDS_HOURS.items() if h >= n]
        missing = sorted(f for f in coldstart.NEEDS_HOURS if f not in live)
        out.append(dict(
            station_id=r["station_id"], name=r["name"], readings=r["n"],
            history_hours=round(h, 1), history_days=round(h / 24.0, 1),
            coverage="full" if h >= coldstart.FULL_HOURS else "provisional",
            checks_active=len(live), checks_total=len(coldstart.NEEDS_HOURS),
            withheld=missing,
            days_to_full=max(0.0, round((coldstart.FULL_HOURS - h) / 24.0, 1))))
    return out


def status(con):
    clock = con.execute("SELECT v FROM meta WHERE k='clock'").fetchone()
    end = con.execute("SELECT v FROM meta WHERE k='source_end'").fetchone()
    counts = {r["status"]: r["n"] for r in
              con.execute("SELECT status, COUNT(*) n FROM station_status GROUP BY status")}
    n_live = con.execute("SELECT COUNT(*) c FROM live_readings").fetchone()["c"]
    n_st = con.execute("SELECT COUNT(*) c FROM stations").fetchone()["c"]
    return dict(clock=clock["v"] if clock else None,
                source_end=end["v"] if end else None,
                counts=counts, readings_received=n_live, stations=n_st)


def stations(con):
    return _rows(con, """
        SELECT s.station_id AS id, s.name, s.state, s.lat, s.lon,
               s.elevation_m AS elevation, s.climate_zone AS zone,
               COALESCE(st.status,'ok')  AS status,
               COALESCE(st.flags,0)      AS flags,
               COALESCE(st.reason,'')    AS reason,
               COALESCE(st.score,0)      AS score,
               st.last_seen
        FROM stations s LEFT JOIN station_status st USING(station_id)
        ORDER BY s.station_id""")


def episodes(con, limit=60):
    return _rows(con, """
        SELECT station_id AS id, name, state, start, end, hours, reason,
               root_cause, action, score, status
        FROM episodes ORDER BY score DESC, hours DESC LIMIT ?""", (int(limit),))


def series(con, station_id, hours=336):
    clock = con.execute("SELECT v FROM meta WHERE k='clock'").fetchone()
    rows = _rows(con, """
        SELECT r.ts, r.temp_c, r.rh_pct, r.dew_point_c, r.pressure_hpa,
               COALESCE(v.flagged,0) AS flagged,
               COALESCE(v.status,'ok') AS status,
               COALESCE(v.score,0) AS score,
               COALESCE(v.reason,'') AS reason,
               COALESCE(v.root_cause,'') AS root_cause,
               COALESCE(v.action,'') AS action,
               COALESCE(v.rules,'') AS rules
        FROM live_readings r
        LEFT JOIN verdicts v ON v.station_id=r.station_id AND v.ts=r.ts
        WHERE r.station_id = ?
        ORDER BY r.ts DESC LIMIT ?""", (station_id, int(hours)))
    rows.reverse()
    meta = _rows(con, "SELECT * FROM stations WHERE station_id=?", (station_id,))
    truth = _rows(con, """
        SELECT start_ts, end_ts, fault_type, param FROM fault_labels
        WHERE station_id=?""", (station_id,))
    return dict(station=meta[0] if meta else None, clock=clock["v"] if clock else None,
                readings=rows, injected_faults=truth)


def metrics():
    p = os.path.join(ROOT, "data", "final_metrics.json")
    if not os.path.exists(p):
        return {}
    return json.load(open(p))


# ----------------------------------------------------------------- neighbours
def _nearest(con, station_id, k=5):
    rows = _rows(con, "SELECT station_id, name, lat, lon, elevation_m FROM stations")
    me = next((r for r in rows if r["station_id"] == station_id), None)
    if me is None:
        return None, []
    import math
    def dist(a, b):
        la1, la2 = math.radians(a["lat"]), math.radians(b["lat"])
        dla = la2 - la1
        dlo = math.radians(b["lon"] - a["lon"])
        h = math.sin(dla/2)**2 + math.cos(la1)*math.cos(la2)*math.sin(dlo/2)**2
        return 6371.0 * 2 * math.asin(math.sqrt(min(1.0, h)))
    others = [r for r in rows if r["station_id"] != station_id]
    for r in others:
        r["km"] = round(dist(me, r), 1)
    others.sort(key=lambda r: r["km"])
    return me, others[:k]


def neighbours(con, station_id, param="temp_c", hours=336):
    """The station beside the five nearest, on the axis the buddy check uses.

    Temperature is reduced to a common elevation first (6.5 degC per km), which
    is exactly what the detector does -- otherwise a hill station always looks
    like it is failing.
    """
    me, near = _nearest(con, station_id)
    if me is None:
        return {"error": "no such station"}
    lapse = 0.0065
    ids = [me["station_id"]] + [n["station_id"] for n in near]
    marks = ",".join("?" * len(ids))
    rows = _rows(con, f"""
        SELECT station_id, ts, {param} AS v FROM live_readings
        WHERE station_id IN ({marks}) AND ts > (
            SELECT MIN(ts) FROM (SELECT ts FROM live_readings
              WHERE station_id=? ORDER BY ts DESC LIMIT ?))
        ORDER BY ts""", tuple(ids) + (station_id, int(hours)))
    elev = {me["station_id"]: me["elevation_m"], **{n["station_id"]: n["elevation_m"] for n in near}}
    by_ts = {}
    for r in rows:
        if r["v"] is None:
            continue
        v = r["v"] + (elev.get(r["station_id"], 0) * lapse if param == "temp_c" else 0)
        by_ts.setdefault(r["ts"], {})[r["station_id"]] = v
    out = []
    for ts in sorted(by_ts):
        d = by_ts[ts]
        mine = d.get(me["station_id"])
        others = sorted(d[i] for i in ids[1:] if i in d)
        if mine is None or not others:
            continue
        mid = others[len(others)//2] if len(others) % 2 else \
              (others[len(others)//2 - 1] + others[len(others)//2]) / 2
        out.append(dict(ts=ts, station=round(mine, 2), neighbours=round(mid, 2),
                        lo=round(others[0], 2), hi=round(others[-1], 2),
                        deviation=round(mine - mid, 2)))
    flags = {r["ts"]: r["flagged"] for r in
             _rows(con, "SELECT ts, flagged FROM verdicts WHERE station_id=?", (station_id,))}
    for r in out:
        r["flagged"] = bool(flags.get(r["ts"], 0))
    return dict(station=me, param=param,
                neighbours=[{"id": n["station_id"], "name": n["name"], "km": n["km"]} for n in near],
                points=out)


# ------------------------------------------------------------- what we missed
def missed(con):
    """Injected faults that overlap the screened window but were never flagged.

    Publishing your own misses is not a weakness in a demo -- it is the fastest
    way to show the numbers were measured rather than chosen.
    """
    win = con.execute("SELECT MIN(ts) a, MAX(ts) b FROM verdicts").fetchone()
    if win is None or win["a"] is None:
        return {"window": None, "caught": 0, "missed": []}
    labels = _rows(con, """
        SELECT f.station_id, f.start_ts, f.end_ts, f.fault_type, f.param, f.n_points,
               s.name, s.state
        FROM fault_labels f JOIN stations s USING(station_id)
        WHERE f.end_ts >= ? AND f.start_ts <= ?""", (win["a"], win["b"]))
    caught, out = 0, []
    for L in labels:
        hit = con.execute(
            "SELECT COUNT(*) c FROM verdicts WHERE station_id=? AND ts>=? AND ts<=? AND flagged=1",
            (L["station_id"], L["start_ts"], L["end_ts"])).fetchone()["c"]
        if hit:
            caught += 1
        else:
            out.append(dict(id=L["station_id"], name=L["name"], state=L["state"],
                            fault_type=L["fault_type"], param=L["param"],
                            start=L["start_ts"], hours=L["n_points"]))
    total = len(labels)
    return dict(window=[win["a"], win["b"]], total=total, caught=caught,
                rate=round(caught / total, 4) if total else None, missed=out)


# --------------------------------------------------------- threshold trade-off
def curve(con):
    """Precomputed precision/recall against the model threshold."""
    raw = con.execute("SELECT v FROM meta WHERE k='pr_curve'").fetchone()
    return json.loads(raw["v"]) if raw else {}


# ------------------------------------------------------- the response layer
def feed(con, station_id=None, hours=336):
    """The quality-controlled stream a downstream system should consume."""
    if station_id:
        rows = _rows(con, """
            SELECT * FROM clean_feed WHERE station_id = ?
            ORDER BY ts DESC LIMIT ?""", (station_id, int(hours)))
        rows.reverse()
    else:
        rows = _rows(con, "SELECT * FROM clean_feed ORDER BY ts DESC LIMIT ?", (int(hours),))
    mix = {r["quality"]: r["n"] for r in
           con.execute("SELECT quality, COUNT(*) n FROM clean_feed GROUP BY quality")}
    raw = con.execute("SELECT v FROM meta WHERE k='repair'").fetchone()
    return dict(mix=mix, accuracy=json.loads(raw["v"]) if raw else [], readings=rows)


def maintenance(con):
    """Sensors whose disagreement with their neighbours is widening."""
    return _rows(con, """
        SELECT d.station_id AS id, s.name, s.state, d.param, d.slope_per_day,
               d.current_level, d.days_to_tolerance, d.severity
        FROM degradation d JOIN stations s USING(station_id)
        ORDER BY d.days_to_tolerance""")


def causes(con):
    """Root-cause breakdown across everything currently flagged."""
    return _rows(con, """
        SELECT root_cause AS cause, COUNT(*) n, MAX(action) AS action
        FROM verdicts WHERE flagged = 1 AND root_cause <> ''
        GROUP BY root_cause ORDER BY n DESC""")
