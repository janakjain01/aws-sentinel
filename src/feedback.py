"""Operator feedback: what a technician says back, and what it changes.

The gap this closes
-------------------
Until now the system talked and nobody answered. A field engineer who visits a
station and finds the sensor perfectly healthy has learned something the model
cannot: that this flag was wrong. Without a way to record it, the same false
alarm is raised every day until the operator stops reading the alerts, which is
how monitoring systems actually die.

What this does -- and, more importantly, what it does NOT do
------------------------------------------------------------
It does NOT retrain the model. Retraining on a handful of field reports would
overfit them, and a gradient-boosted model retrained nightly on shifting labels
is a way to make a system unpredictable, not adaptive.

What it does is narrower and defensible:

  1. Stores every confirmation and rejection as a durable label, keyed to the
     exact reading. That store is the training set a future retrain would use,
     and export_training_labels() hands it over in the shape model.train wants.
  2. Adapts the DECISION THRESHOLD per station from those labels. A station
     whose flags keep coming back rejected has its bar raised; one whose flags
     keep being confirmed has it lowered. Bounded on both sides so feedback can
     tune the system but never switch it off.
  3. Mutes a specific RULE at a specific station after repeated rejections with
     no confirmations -- the "this pressure sensor reads 4 hPa low and always
     has, stop telling me" case. Muting is recorded, reversible, and shown in
     the API, never silent.

The adaptation is deliberately a simple, auditable estimator: a Beta-Binomial
posterior on "what share of this station's flags are real", with a prior that
starts at the network-wide rate. An operator can be shown the arithmetic. That
matters more here than squeezing out another point of accuracy, because the
person acting on it has to be able to argue with it.
"""
import json
import time

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    station_id TEXT NOT NULL,
    ts         TEXT NOT NULL,          -- the reading being judged
    verdict    TEXT NOT NULL,          -- 'confirmed' | 'rejected'
    root_cause TEXT,                   -- what we said it was
    rules      TEXT,                   -- which rules fired, comma separated
    actual     TEXT,                   -- what the engineer found, free text
    operator   TEXT,
    note       TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fb_station ON feedback(station_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_fb_reading ON feedback(station_id, ts);

-- what the feedback has changed. Kept as a table, not held in memory, so the
-- state of the system is inspectable and survives a restart.
CREATE TABLE IF NOT EXISTS trust (
    station_id  TEXT PRIMARY KEY,
    n_confirmed INTEGER NOT NULL DEFAULT 0,
    n_rejected  INTEGER NOT NULL DEFAULT 0,
    precision   REAL,                  -- posterior mean
    threshold   REAL,                  -- model threshold to use for this station
    muted_rules TEXT,                  -- rules switched off here, comma separated
    updated_at  TEXT
);
"""

# how far feedback is allowed to move the bar. Outside this the operator is
# effectively disabling detection, which should be an explicit decision, not a
# side effect of clicking "not a fault" a few times.
THRESHOLD_MIN = 0.20
THRESHOLD_MAX = 0.80
PRIOR_STRENGTH = 8.0        # pseudo-observations; ~8 reports before it moves much
MUTE_AFTER = 5              # rejections of one rule at one station, with no
                            # confirmations, before that rule is muted there


def init(con):
    con.executescript(SCHEMA)
    con.commit()


def record(con, station_id, ts, verdict, root_cause="", rules="", actual="",
           operator="", note=""):
    """Store one field report. Re-reporting the same reading overwrites it --
    the engineer's latest word wins, and history is the audit trail, not the
    state."""
    if verdict not in ("confirmed", "rejected"):
        raise ValueError("verdict must be 'confirmed' or 'rejected'")
    init(con)
    con.execute(
        """INSERT INTO feedback(station_id, ts, verdict, root_cause, rules, actual,
                                operator, note, created_at)
           VALUES(?,?,?,?,?,?,?,?,?)
           ON CONFLICT(station_id, ts) DO UPDATE SET
             verdict=excluded.verdict, root_cause=excluded.root_cause,
             rules=excluded.rules, actual=excluded.actual,
             operator=excluded.operator, note=excluded.note,
             created_at=excluded.created_at""",
        (station_id, str(ts), verdict, root_cause, rules, actual, operator, note,
         time.strftime("%Y-%m-%d %H:%M:%S")))
    con.commit()
    return recompute(con, station_id)


def _posterior(n_conf, n_rej, prior_rate):
    """Beta-Binomial posterior mean for 'share of flags here that are real'."""
    a = prior_rate * PRIOR_STRENGTH + n_conf
    b = (1.0 - prior_rate) * PRIOR_STRENGTH + n_rej
    return float(a / (a + b))


def _threshold_from(precision, base_threshold):
    """Map that estimate onto a threshold.

    A station running at the network-wide precision keeps the network-wide
    threshold. Below it, the bar rises; above it, the bar falls. Linear, so the
    relationship can be read off a chart and argued with.
    """
    t = base_threshold + (0.5 - precision) * 0.6
    return float(min(max(t, THRESHOLD_MIN), THRESHOLD_MAX))


def recompute(con, station_id=None, base_threshold=0.40, prior_rate=0.5):
    """Refresh the trust table from the stored reports."""
    init(con)
    where, args = "", []
    if station_id:
        where, args = "WHERE station_id = ?", [station_id]
    rows = pd.read_sql_query(
        f"""SELECT station_id,
                   SUM(verdict='confirmed') AS n_confirmed,
                   SUM(verdict='rejected')  AS n_rejected
            FROM feedback {where} GROUP BY station_id""", con, params=args)
    out = []
    for r in rows.itertuples():
        prec = _posterior(int(r.n_confirmed), int(r.n_rejected), prior_rate)
        thr = _threshold_from(prec, base_threshold)
        muted = _muted_rules(con, r.station_id)
        con.execute(
            """INSERT INTO trust(station_id, n_confirmed, n_rejected, precision,
                                 threshold, muted_rules, updated_at)
               VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(station_id) DO UPDATE SET
                 n_confirmed=excluded.n_confirmed, n_rejected=excluded.n_rejected,
                 precision=excluded.precision, threshold=excluded.threshold,
                 muted_rules=excluded.muted_rules, updated_at=excluded.updated_at""",
            (r.station_id, int(r.n_confirmed), int(r.n_rejected), round(prec, 4),
             round(thr, 4), ",".join(muted), time.strftime("%Y-%m-%d %H:%M:%S")))
        out.append(dict(station_id=r.station_id, precision=round(prec, 4),
                        threshold=round(thr, 4), muted_rules=muted,
                        n_confirmed=int(r.n_confirmed), n_rejected=int(r.n_rejected)))
    con.commit()
    return out[0] if station_id and out else out


def _muted_rules(con, station_id):
    """Rules rejected MUTE_AFTER times at this station and never confirmed."""
    rows = con.execute(
        "SELECT verdict, rules FROM feedback WHERE station_id = ?", (station_id,)
    ).fetchall()
    rej, conf = {}, set()
    for verdict, rules in rows:
        for r in (rules or "").split(","):
            r = r.strip()
            if not r:
                continue
            if verdict == "rejected":
                rej[r] = rej.get(r, 0) + 1
            else:
                conf.add(r)
    return sorted(r for r, n in rej.items() if n >= MUTE_AFTER and r not in conf)


def load_trust(con):
    """{station_id: {threshold, muted_rules}} -- what the screener should apply."""
    try:
        rows = con.execute(
            "SELECT station_id, threshold, muted_rules FROM trust").fetchall()
    except Exception:
        return {}
    return {sid: dict(threshold=float(thr),
                      muted=[m for m in (mut or "").split(",") if m])
            for sid, thr, mut in rows}


def apply_trust(screened, trust, base_threshold=0.40):
    """Re-decide `flagged` using each station's own threshold and mutes.

    Applied after screening, never inside it: the rules and the score are what
    they are, and the operator's history changes only what we choose to raise.
    That separation is what keeps the evaluation honest -- the numbers on the
    deck are measured with feedback empty, exactly as a new deployment starts.
    """
    if not trust or len(screened) == 0:
        return screened
    out = screened.copy()
    thr = out["station_id"].map(
        {k: v["threshold"] for k, v in trust.items()}).fillna(base_threshold)
    rule_cols = [c for c in out.columns if c.startswith("rule_") and c != "rule_count"]
    muted_any = pd.Series(False, index=out.index)
    for sid, t in trust.items():
        if not t["muted"]:
            continue
        sel = out["station_id"] == sid
        for m in t["muted"]:
            col = f"rule_{m}"
            if col in out.columns:
                out.loc[sel, col] = False
                muted_any |= sel
    out["rule_count"] = out[rule_cols].sum(axis=1)
    out["flag_rule"] = out["rule_count"] > 0
    out["flag_model"] = out["score"] > thr
    out["flagged"] = out["flag_rule"] | out["flag_model"]
    out["threshold_applied"] = thr
    return out


def export_training_labels(con):
    """Field reports as (station_id, ts, y) -- the training set a retrain uses.

    Deliberately a separate step. Collecting labels is safe and continuous;
    retraining on them is a decision someone makes, reviews and can roll back.
    """
    df = pd.read_sql_query(
        "SELECT station_id, ts, verdict, root_cause, actual FROM feedback", con)
    if len(df):
        df["y"] = (df["verdict"] == "confirmed").astype(int)
    return df


def summary(con):
    """What the feedback loop has actually done, for the dashboard."""
    init(con)
    fb = pd.read_sql_query("SELECT verdict FROM feedback", con)
    tr = pd.read_sql_query("SELECT * FROM trust", con)
    return dict(
        n_reports=int(len(fb)),
        n_confirmed=int((fb["verdict"] == "confirmed").sum()) if len(fb) else 0,
        n_rejected=int((fb["verdict"] == "rejected").sum()) if len(fb) else 0,
        stations_adapted=int(len(tr)),
        thresholds=json.loads(tr[["station_id", "threshold", "precision"]].to_json(
            orient="records")) if len(tr) else [],
        muted=[dict(station_id=r.station_id, rules=r.muted_rules)
               for r in tr.itertuples() if r.muted_rules],
    )
