"""Root-cause classification and sensor-degradation forecasting.

Two of the problem statement's objectives that a detector alone does not meet:

  ROOT CAUSE     the statement asks for "root-cause classification" as an
                 explicit output, not just a free-text reason. Every flagged
                 reading is assigned one of the six documented fault classes,
                 derived from which rule fired -- so the class is traceable to a
                 deterministic test, never to a model guess.

  DEGRADATION    "predict possible sensor degradation and maintenance
                 requirements". A sensor rarely fails instantly; its
                 disagreement with its neighbours widens first. We fit a trend
                 to that disagreement and project when it crosses tolerance,
                 which converts a fault report into a maintenance schedule.
"""
import numpy as np
import pandas as pd

CLASSES = ["DEAD", "INCONSISTENT", "STUCK", "SPIKE", "NOISE", "DRIFT", "OUT_OF_RANGE"]

# which rule implies which class, in priority order
# Order matters: the FIRST match wins, so this list has to run cause-before-
# symptom. Measured, not guessed -- scripts/eval_root_cause.py scores the label
# against the fault that was actually injected. The original order put
# OUT_OF_RANGE and SPIKE above DRIFT and NOISE, which meant a sensor that had
# drifted until it left its valid range was reported as "replace the sensor"
# when the true answer was "recalibrate it", and a noise burst was reported as
# a wiring spike. Causes now sort above the symptoms they produce.
RULE_TO_CLASS = [
    ("rule_DEAD_missing",   "DEAD"),          # unambiguous
    ("rule_GAP_",           "DEAD"),          # one channel silent, not the station
    ("rule_PHYSICS_dewpoint", "INCONSISTENT"), # unambiguous
    ("rule_STUCK_",         "STUCK"),         # unambiguous
    ("rule_DRIFT_",         "DRIFT"),         # a sustained level shift IS the cause
    ("rule_BUDDY_",         "DRIFT"),
    ("rule_NOISE_",         "NOISE"),         # above STEP: noise produces big steps
    ("rule_STEP_",          "SPIKE"),
    ("rule_RANGE_",         "OUT_OF_RANGE"),  # a symptom: only if nothing explains it
    ("rule_CLIMO_",         "SPIKE"),
]

# A second reorder was tried here and REJECTED, recorded so nobody tries it again.
#
# The problem statement's own example -- 55 degC with high humidity and abnormal
# pressure while neighbours read normally -- comes out of this list as DRIFT,
# recommending recalibration, when the honest answer is SPIKE and "inspect the
# wiring". The obvious fix is that disagreeing with your neighbours only means
# drift if the value did not also JUMP: a sensor that spiked for one hour
# disagrees with its neighbours too. So we tried inserting
#
#     ("rule_STEP_", not "rule_DRIFT_", "SPIKE")
#
# above the BUDDY line, and measured it the same way as everything else:
#
#     current order   overall 73.6%   SPIKE 16.7%   DRIFT 23.6%   NOISE 39.8%
#     with that rule  overall 70.7%   SPIKE 33.3%   DRIFT 10.2%   NOISE 18.8%
#
# It fixes the example and costs three points overall, because a drifting or
# noisy sensor produces big hour-to-hour steps too, so the new rule steals far
# more rows from DRIFT and NOISE than it wins on SPIKE -- and SPIKE is only 24 of
# the 3,663 scored readings, so it cannot pay for the loss. The measured order
# stays. The example case is still labelled DRIFT, and that is part of the 26%
# this file gets wrong; it is stated rather than tuned away on one case.

ACTION = {
    "DEAD":         "Check power supply and communications link",
    "INCONSISTENT": "Cross-check humidity and temperature probes together",
    "STUCK":        "Replace or reseat the frozen sensor",
    "SPIKE":        "Inspect wiring and connector for intermittent contact",
    "NOISE":        "Inspect wiring, shielding and grounding",
    "DRIFT":        "Recalibrate against a reference instrument",
    "OUT_OF_RANGE": "Sensor reading outside instrument limits - replace",
}


def classify(df):
    """Assign one root-cause class per row, from the rules that actually fired."""
    cls = pd.Series("", index=df.index, dtype=object)
    cols = list(df.columns)
    for prefix, name in RULE_TO_CLASS:
        matching = [c for c in cols if c.startswith(prefix)]
        if not matching:
            continue
        fired = df[matching].fillna(False).any(axis=1)
        cls = cls.mask((cls == "") & fired, name)
    # flagged by the model alone, with no rule to name it
    if "flagged" in df:
        cls = cls.mask((cls == "") & df["flagged"].astype(bool), "STATISTICAL")
    return cls


def classify_row(fired, flagged=False):
    """Same decision as classify(), for one reading held as a plain mapping.

    The streaming path judges one reading at a time; wrapping it in a DataFrame
    just to reuse classify() cost more than the rest of the verdict put
    together. Both read the SAME RULE_TO_CLASS list, so the two paths cannot
    disagree about what a fired rule means.
    """
    for prefix, name in RULE_TO_CLASS:
        key = prefix[len("rule_"):] if prefix.startswith("rule_") else prefix
        for k, v in fired.items():
            if v and k.startswith(key):
                return name
    return "STATISTICAL" if flagged else ""


def recommended_action(cls_series):
    return cls_series.map(lambda c: ACTION.get(c, "Review the station's recent readings"))


def degradation(screened, params=("temp_c", "rh_pct", "pressure_hpa"),
                window_days=30, alarm_nz=6.0, horizon_days=90):
    """Per station and parameter, is the disagreement with neighbours widening?

    Fits a least-squares trend to |normalised neighbour deviation| over the
    trailing window. A positive slope means the sensor is drifting away from its
    neighbours steadily -- the signature of a sensor going out of calibration
    before it fails outright. Projecting the trend to the alarm level gives an
    estimated number of days until the station needs attention.
    """
    if len(screened) == 0:
        return pd.DataFrame(columns=["station_id", "param", "slope_per_day",
                                     "days_to_tolerance", "severity"])
    now = screened["ts"].max()
    win = screened[screened["ts"] > now - pd.Timedelta(days=window_days)]
    rows = []
    for sid, g in win.groupby("station_id"):
        for p in params:
            col = f"nz_{p}"
            if col not in g:
                continue
            d = g[["ts", col]].dropna()
            if len(d) < 72:
                continue
            t = (d["ts"] - d["ts"].min()).dt.total_seconds().to_numpy() / 86400.0
            y = d[col].abs().to_numpy()
            if float(np.max(t) - np.min(t)) < 5:   # numpy 2 removed ndarray.ptp()
                continue
            slope, intercept = np.polyfit(t, y, 1)
            level = float(y[-24:].mean())
            if slope <= 1e-3 or level <= 0:
                continue
            days = (alarm_nz - level) / slope
            if not np.isfinite(days) or days < 0 or days > horizon_days:
                continue
            rows.append(dict(station_id=sid, param=p,
                             slope_per_day=round(float(slope), 4),
                             current_level=round(level, 2),
                             days_to_tolerance=int(round(days)),
                             severity="high" if days < 21 else "watch"))
    out = pd.DataFrame(rows)
    return out.sort_values("days_to_tolerance") if len(out) else out
