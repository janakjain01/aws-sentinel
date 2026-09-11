"""The live screening engine.

Given a trailing window of readings, it produces one verdict per reading:
a status, a severity score, and a reason a technician can act on.

The window must be at least 30 days long, because the drift test compares a
3-day mean against a 30-day baseline. Anything shorter and drift is invisible.
"""
import numpy as np
import pandas as pd

import baselines as bl
import coldstart
import detect
import diagnose
import feedback as fbk
import model as mdl
import repair

WINDOW_DAYS = 45
PARAMS = detect.PARAMS


def screen(window, stations, base, bundle=None, trust=None):
    """Screen a trailing window. Returns the same rows plus verdict columns.

    `trust` is the operator-feedback state (see feedback.load_trust). Passing it
    changes which flags are RAISED; it never changes the rules or the score, so
    the measured accuracy is unaffected and reproducible with feedback empty.
    """
    if len(window) == 0:
        return window.assign(status="ok", score=0.0, reason="", rule_count=0)

    df = window.merge(
        stations[["station_id", "elevation_m", "lat", "lon", "name", "state"]],
        on="station_id", how="left")

    df = bl.apply_to(df, base)                 # z_<param> from the stored baseline
    df = detect.neighbour_residuals(df, stations, k=5)
    df = detect.ml_features(df)
    df = detect.apply_rules(df)
    # Withhold any test this station has not yet earned the history for, and say
    # which. A four-day-old station is monitored, just with fewer checks.
    df = coldstart.apply(df)

    df["score"] = mdl.score(bundle, df)
    thr = bundle["threshold"] if bundle else 1.1
    df["flag_rule"] = df["rule_count"] > 0
    df["flag_model"] = df["score"] > thr
    df["flagged"] = df["flag_rule"] | df["flag_model"]
    if trust:
        df = fbk.apply_trust(df, trust, base_threshold=thr)

    # A rule naming the fault always wins the explanation; the model only ranks.
    df["reason"] = ""
    hit = df["flagged"]
    if hit.any():
        df.loc[hit, "reason"] = df.loc[hit].apply(detect.describe, axis=1)

    df["status"] = np.where(df["rule_DEAD_missing"].fillna(False), "offline",
                     np.where(df["flag_rule"] & (df["score"] > 0.5), "fault",
                       np.where(df["flagged"], "suspect", "ok")))

    # explicit root-cause class and the action it implies -- both are named
    # outputs in the problem statement, not derivable from a free-text reason
    df["root_cause"] = diagnose.classify(df)
    df["action"] = diagnose.recommended_action(df["root_cause"])

    # which features drove the model's score on the rows it flagged
    df["drivers"] = ""
    ml_only = df["flag_model"] & ~df["flag_rule"]
    if ml_only.any():
        sub = df[ml_only]
        attrs = mdl.attribute(bundle, sub)
        df.loc[ml_only, "drivers"] = [
            ", ".join(f"{k.replace('nz_', 'vs neighbours ').replace('z_', 'vs own history ')}"
                      f"{'+' if v > 0 else ''}{v:.2f}" for k, v in a) or "combined residuals"
            for a in attrs]
    return df


def respond(screened):
    """Quarantine, reconstruct or bias-correct -- the response layer.

    The statement asks for corrected/imputed values and, in its closing Grand
    Challenge, for a "self-healing" network. Nothing here overwrites a reading
    silently: every served value carries how it was produced and how far it can
    be trusted.
    """
    return repair.build_feed(screened)


def station_health(screened, hours=168):
    """Roll per-reading verdicts up into one status per station."""
    if len(screened) == 0:
        return pd.DataFrame(columns=["station_id", "status", "flags", "reason", "last_seen"])
    now = screened["ts"].max()
    recent = screened[screened["ts"] > now - pd.Timedelta(hours=hours)]
    rows = []
    for sid, g in recent.groupby("station_id"):
        flags = int(g["flagged"].sum())
        offline = bool(g["rule_DEAD_missing"].fillna(False).any())
        if offline:
            status = "offline"
        elif flags >= 12:
            status = "fault"
        elif flags >= 2:
            status = "suspect"
        else:
            status = "ok"
        worst = g[g["flagged"]].sort_values("score", ascending=False)
        rows.append(dict(
            station_id=sid, status=status, flags=flags,
            reason=(worst.iloc[0]["reason"] if len(worst) else ""),
            score=float(worst.iloc[0]["score"]) if len(worst) else 0.0,
            last_seen=g["ts"].max().isoformat(),
        ))
    return pd.DataFrame(rows)


def episodes(screened, gap_hours=2, limit=200):
    """Collapse consecutive flagged readings into fault episodes."""
    fl = screened[screened["flagged"]].copy()
    if len(fl) == 0:
        return pd.DataFrame(columns=["station_id", "name", "state", "start", "hours",
                                     "reason", "score", "status"])
    fl = fl.sort_values(["station_id", "ts"])
    newgrp = fl.groupby("station_id")["ts"].diff().dt.total_seconds().fillna(1e9) > gap_hours * 3600
    fl["grp"] = newgrp.groupby(fl["station_id"]).cumsum()
    out = []
    for (sid, _), g in fl.groupby(["station_id", "grp"]):
        named = g[g["rule_count"] > 0]
        rep = (named if len(named) else g).iloc[0]
        out.append(dict(
            station_id=sid, name=str(rep["name"]), state=str(rep["state"]),
            start=g["ts"].min().isoformat(), end=g["ts"].max().isoformat(),
            hours=int(len(g)), reason=str(rep["reason"]),
            root_cause=str(rep.get("root_cause", "")), action=str(rep.get("action", "")),
            score=round(float(g["score"].max()), 3),
            status=("offline" if g["rule_DEAD_missing"].fillna(False).any()
                    else "fault" if len(g) >= 12 else "suspect"),
        ))
    ep = pd.DataFrame(out)
    return ep.sort_values(["score", "hours"], ascending=False).head(limit)
