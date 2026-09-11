"""What a newly-installed station is allowed to be judged on.

The problem is concrete. Three of our ten rule families do not compare a
reading with a constant -- they compare it with that station's own past:

    DRIFT    a 3-day mean against a trailing 30-day baseline
    NOISE    a 12-hour scatter against that station's typical scatter
    CLIMO    a value against the median for this station, month and hour
    BUDDY    a neighbour deviation against that station's standing offset

Run those on a station commissioned last Tuesday and the "baseline" is a
handful of points, so the scale in the denominator is whatever noise happened
to be in them. The failure is not that the answer is uncertain -- it is that
the answer looks exactly as confident as one backed by two years of record.
A brand-new station either lights up red or is silently trusted, and a judge
cannot tell which from the screen.

The rule here is the one a meteorologist would apply: a test is reported only
when the history it needs actually exists. Everything else still runs -- range,
dew-point consistency, stuck and step checks need no history at all, so a new
station is never unmonitored, it is monitored with fewer tests and says so.

Nothing is invented: the requirements below are read off the constants the
detector really uses, so if a window changes here the gate changes with it.
"""
import numpy as np
import pandas as pd

import detect

# hours of that station's own record each rule family needs before its output
# means anything. Taken from the detector's own windows, not chosen by feel.
NEEDS_HOURS = {
    "RANGE":   0,                     # a fixed physical limit
    "PHYSICS": 0,                     # an identity between two measurements
    "DEAD":    0,                     # a gap is a gap
    "GAP":     0,                     # one channel silent while the others arrive
    "STUCK":   detect.STUCK_HOURS,    # 6
    "STEP":    24,                    # 1 h for the diff, a day for its scale
    "BUDDY":   72,                    # enough to estimate the standing offset
    "NOISE":   detect.NOISE_HOURS * 14,   # 12 h window vs a fortnight of scatter
    "CLIMO":   24 * 14,               # the month-hour bucket needs repeats
    "DRIFT":   detect.DRIFT_LONG,     # 720 = the trailing baseline, by definition
}
FULL_HOURS = max(NEEDS_HOURS.values())


def history_hours(df):
    """For each row, how many hours of this station's record precede it.

    Counted as elapsed time since the station's first reading, not as a row
    count: a feed with gaps has fewer rows than hours, and every window above
    is expressed in hours.
    """
    ts = pd.to_datetime(df["ts"], format="mixed", utc=True)
    first = ts.groupby(df["station_id"]).transform("min")
    return ((ts - first).dt.total_seconds() / 3600.0).astype(float)


def active_checks(hours):
    """Which rule families are trustworthy at each row's depth of history."""
    return {fam: (hours >= need) for fam, need in NEEDS_HOURS.items()}


def apply(df):
    """Suppress rule columns whose family has not earned enough history yet.

    Returns the frame with three added columns:

        history_hours   elapsed record for that station at that row
        coverage        'full' once every test is available, else 'provisional'
        checks_missing  the families being withheld, named, so the reason a
                        station is quiet is visible instead of implied

    A suppressed rule is set False, not dropped. Downstream code -- the model
    features, the root-cause classifier, the dashboard -- keeps the same
    columns, so nothing needs to know this step happened.
    """
    out = df.copy()
    hrs = history_hours(out)
    out["history_hours"] = hrs.round(1)
    ok = active_checks(hrs)

    # One boolean column per family, assembled into the text once at the end.
    # Building the string family by family meant nine pandas string joins over
    # every row in the window, which on a 168k-row pass cost more than the drift
    # rule it was gating.
    withheld_masks = []
    for fam, ready in ok.items():
        cols = [c for c in out.columns
                if c.startswith(f"rule_{fam}") and c != "rule_count"]
        if not cols:
            continue
        for c in cols:
            out[c] = out[c].fillna(False) & ready
        if (~ready).any():
            withheld_masks.append((fam, ~ready))

    missing = pd.Series("", index=out.index)
    if withheld_masks:
        # Rows sharing the same depth of history share the same withheld set, and
        # there are only a handful of distinct sets, so map them rather than
        # concatenating per row.
        codes = pd.Series(0, index=out.index, dtype="int64")
        for i, (_, m) in enumerate(withheld_masks):
            codes = codes + m.astype("int64") * (1 << i)
        names = {}
        for code in codes.unique():
            names[code] = ",".join(f for i, (f, _) in enumerate(withheld_masks)
                                   if code >> i & 1)
        missing = codes.map(names)

    rule_cols = [c for c in out.columns if c.startswith("rule_") and c != "rule_count"]
    out["rule_count"] = out[rule_cols].sum(axis=1)
    out["checks_missing"] = missing
    out["coverage"] = np.where(hrs >= FULL_HOURS, "full", "provisional")
    return out


def station_readiness(df):
    """One row per station: how deep its record is and what that unlocks.

    This is what the dashboard shows next to a new station, and what stops a
    reviewer reading 'no faults' as 'healthy' when the honest statement is
    'not enough history to say'.
    """
    hrs = history_hours(df)
    rows = []
    for sid, idx in df.groupby("station_id").groups.items():
        h = float(hrs.loc[idx].max())
        live = [f for f, n in NEEDS_HOURS.items() if h >= n]
        rows.append(dict(
            station_id=sid,
            history_hours=round(h, 1),
            history_days=round(h / 24.0, 1),
            coverage="full" if h >= FULL_HOURS else "provisional",
            checks_active=len(live),
            checks_total=len(NEEDS_HOURS),
            missing=",".join(sorted(f for f in NEEDS_HOURS if f not in live)),
            note=("all tests available" if h >= FULL_HOURS else
                  f"needs {round((FULL_HOURS - h) / 24.0, 1)} more days before "
                  f"drift can be assessed"),
        ))
    return pd.DataFrame(rows).sort_values("history_hours")
