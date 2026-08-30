"""Replay worker: advances the clock, admits readings, re-screens, writes verdicts.

In production this loop is driven by real arriving telemetry. Here it plays a
year of recorded data at an accelerated rate so the service can be watched
working. Nothing downstream can tell the difference -- the engine sees the same
table either way.

    python scripts/replay.py --once          screen the current window and exit
    python scripts/replay.py --speed 24      advance 24 simulated hours per tick
"""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
import db, engine, baselines as bl, model as mdl

ROOT = os.path.join(os.path.dirname(__file__), "..")
DB = os.path.join(ROOT, "data", "aws.db")


def read_ts(df, col="ts"):
    df[col] = pd.to_datetime(df[col], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
    return df


def admit(con, upto):
    """Move every source reading up to `upto` into the arrived table."""
    cur = con.execute(
        "INSERT OR IGNORE INTO live_readings "
        "SELECT * FROM source_readings WHERE ts <= ?", (upto.strftime("%Y-%m-%d %H:%M:%S%z"),))
    con.commit()
    return cur.rowcount


def rescreen(con, stations, base, bundle):
    clock = pd.Timestamp(db.get_meta(con, "clock"))
    lo = clock - pd.Timedelta(days=engine.WINDOW_DAYS)
    win = read_ts(pd.read_sql_query(
        "SELECT * FROM live_readings WHERE ts > ? AND ts <= ? ORDER BY station_id, ts",
        con, params=(lo.strftime("%Y-%m-%d %H:%M:%S%z"), clock.strftime("%Y-%m-%d %H:%M:%S%z"))))
    if win.empty:
        return 0, 0
    scr = engine.screen(win, stations, base, bundle)

    v = scr[["station_id", "ts", "status", "score", "reason", "rule_count", "flagged"]].copy()
    v["ts"] = v["ts"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
    v["flagged"] = v["flagged"].astype(int)
    v["rule_count"] = v["rule_count"].astype(int)
    con.execute("DELETE FROM verdicts")
    v.to_sql("verdicts", con, if_exists="append", index=False)

    st = engine.station_health(scr)
    con.execute("DELETE FROM station_status")
    if len(st):
        st.to_sql("station_status", con, if_exists="append", index=False)

    ep = engine.episodes(scr)
    con.execute("DELETE FROM episodes")
    if len(ep):
        ep.to_sql("episodes", con, if_exists="append", index=False)

    _pr_curve(con, scr)
    con.commit()
    return len(scr), int(scr["flagged"].sum())


def _pr_curve(con, scr):
    """Precision/recall against the model threshold, over the screened window.

    Computed here rather than in the browser so the slider is instant, and so it
    is scored against the injected ground truth rather than against itself.
    """
    import json, numpy as np
    lab = read_ts(read_ts(pd.read_sql_query("SELECT * FROM fault_labels", con), "start_ts"), "end_ts")
    truth = pd.Series(False, index=scr.index)
    for r in lab.itertuples():
        truth |= ((scr["station_id"] == r.station_id) &
                  (scr["ts"] >= r.start_ts) & (scr["ts"] <= r.end_ts))
    y = truth.to_numpy()
    score = scr["score"].to_numpy()
    rules = scr["flag_rule"].to_numpy()
    pts = []
    for t in np.round(np.arange(0.02, 1.0, 0.02), 2):
        for name, pred in (("model", score > t), ("hybrid", (score > t) | rules)):
            tp = int((y & pred).sum()); fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            pts.append(dict(t=float(t), mode=name, precision=round(pr, 4), recall=round(rc, 4),
                            f1=round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0,
                            flagged=int(pred.sum())))
    db.set_meta(con, "pr_curve", json.dumps(dict(
        points=pts, n_rows=int(len(scr)), n_faulty=int(y.sum()),
        rules_only=dict(flagged=int(rules.sum()),
                        precision=round(float((y & rules).sum() / max(1, rules.sum())), 4),
                        recall=round(float((y & rules).sum() / max(1, y.sum())), 4)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="one screening pass, then exit")
    ap.add_argument("--speed", type=int, default=6, help="simulated hours admitted per tick")
    ap.add_argument("--tick", type=float, default=5.0, help="real seconds between ticks")
    ap.add_argument("--rescreen-every", type=int, default=4, help="ticks between screening passes")
    a = ap.parse_args()

    con = db.connect(DB)
    stations = pd.read_sql_query("SELECT * FROM stations", con)
    base = bl.load(con)
    bundle = mdl.load()
    print(f"engine ready - {len(stations)} stations, "
          f"{'model loaded' if bundle else 'NO MODEL (rules only)'}", flush=True)

    if a.once:
        t = time.time()
        n, f = rescreen(con, stations, base, bundle)
        print(f"screened {n:,} readings, {f:,} flagged, in {time.time()-t:.1f}s", flush=True)
        return

    end = pd.Timestamp(db.get_meta(con, "source_end"))
    i = 0
    while True:
        clock = pd.Timestamp(db.get_meta(con, "clock")) + pd.Timedelta(hours=a.speed)
        if clock > end:
            clock = end
        admit(con, clock)
        db.set_meta(con, "clock", clock.isoformat())
        i += 1
        if i % a.rescreen_every == 0:
            t = time.time()
            n, f = rescreen(con, stations, base, bundle)
            print(f"[{clock:%d %b %H:%M}] screened {n:,}, flagged {f:,} "
                  f"({time.time()-t:.1f}s)", flush=True)
        if clock >= end:
            print("reached end of recorded data", flush=True)
            return
        time.sleep(a.tick)


if __name__ == "__main__":
    main()
