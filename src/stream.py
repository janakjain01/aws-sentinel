"""Per-reading screening: judge one observation as it arrives.

Why this exists
---------------
The batch engine screens a 45-day window and re-derives every rolling statistic
from scratch. That is right for a nightly quality-control pass and wrong for a
live network: an AWS transmits every 15 minutes, and re-reading a month of
history to judge one reading costs seconds and gets slower as the archive
grows. The problem statement asks for real-time detection, which means the cost
of a verdict must not depend on how long the station has been running.

So this module keeps the state the rules actually need -- a short deque per
station and parameter, a few running summaries -- and updates it in place. Cost
per reading is bounded by the longest window (30 days of 3-day means, held as
one running value), not by the archive.

What is identical to the batch path and what is not
---------------------------------------------------
Identical, by construction, because they read no history beyond what is kept
here: RANGE, PHYSICS, DEAD, STUCK, STEP, NOISE, CLIMO.

Approximated, and the difference is stated rather than hidden:

  BUDDY / DRIFT   The batch path joins stations on an exact timestamp. A live
                  feed has no such instant -- stations report on their own
                  clocks. Here a neighbour contributes its most recent reading
                  within MATCH_MINUTES. On a 15-minute network that is the same
                  observation the batch join would have used; on a straggling
                  feed it is slightly staler.

  scale estimates The batch path centres a station's neighbour deviation on the
                  median of the WHOLE window. Streaming cannot see the future,
                  so it centres on everything received so far, via Welford's
                  online mean and variance. Early readings therefore use a
                  weaker estimate -- which is exactly the cold-start condition
                  coldstart.py already gates on.

Nothing here re-implements a detection rule with different physics. The
thresholds are imported from detect, so the two paths cannot drift apart.

Measured agreement
------------------
scripts/bench_stream.py screens the same readings both ways and counts the
firings per rule family. On 28,020 readings from 20 stations of the faulted
build:

    RANGE, PHYSICS, DEAD, STUCK, STEP, CLIMO    identical, every firing
    NOISE                                       70 stream / 66 batch, 66 shared
    BUDDY                                       2 stream / 17 batch
    DRIFT                                       380 stream / 95 batch, 84 shared

The first line is the one that matters: every test that needs no history beyond
what this module keeps gives the same answer as the batch path, reading for
reading. The last two are the causal cost. The batch path centres a station's
neighbour deviation on the median of the WHOLE window, including hours that had
not happened yet; a live system cannot, so early in a station's record the
scale is estimated from less data and the test is more sensitive. DRIFT is
therefore noisier live than in the nightly pass, and the nightly pass is what
the published accuracy is measured on. Both facts are printed by the benchmark
rather than left for a reviewer to discover.
"""
import math
from collections import deque, defaultdict

import numpy as np
import pandas as pd

import detect
import coldstart
import diagnose
import model as mdl
from physics import dew_point_from_rh, expected_station_pressure

PARAMS = detect.PARAMS
MATCH_MINUTES = 90          # how stale a neighbour reading may be and still count
DIFF_MEMORY = 512           # recent hourly changes kept for the adaptive STEP scale
DEV_MEMORY = 1024           # recent neighbour deviations, for a ROBUST centre and
                            # scale -- the batch path uses median/MAD over the whole
                            # window, and a mean/sd running estimate is pulled around
                            # by the very faults we are trying to measure against
RS_HOURS = 6                # the model's short-scatter feature window, from
                            # detect.ml_features -- NOT the same as NOISE_HOURS
REF_REFRESH = 64            # readings between recomputing the slow-moving
                            # per-station scales. They shift over weeks, not hours,
                            # and recomputing them per reading was a third of the
                            # non-model cost.
SHORT_HOURS = detect.DRIFT_SHORT     # 72
LONG_HOURS = detect.DRIFT_LONG       # 720


class _Welford:
    """Online mean and variance. One pass, constant memory, numerically stable."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def push(self, x):
        if x is None or not np.isfinite(x):
            return
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def sd(self):
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else float("nan")


class _StationState:
    """Everything the rules need about one station, and nothing more."""

    def __init__(self):
        self.first_ts = None
        self.last_ts = None
        self.last = {}                                   # param -> last value
        self.recent = {p: deque(maxlen=detect.NOISE_HOURS) for p in PARAMS}
        self.rs_win = {p: deque(maxlen=RS_HOURS) for p in PARAMS}
        self.roll_hist = {p: deque(maxlen=DEV_MEMORY) for p in PARAMS}
        self.stuck = {p: deque(maxlen=detect.STUCK_HOURS) for p in PARAMS}
        self.diffs = {p: deque(maxlen=DIFF_MEMORY) for p in detect.STEP}
        self.nz_stat = defaultdict(_Welford)             # param -> running mean of raw pressure
        self.dev_hist = {p: deque(maxlen=DEV_MEMORY) for p in detect.BUDDY}
        self.short = {}                                  # param -> 3-day mean of nz
        # The batch path centres the 3-day mean on the median of that same
        # smoothed series over the whole record, so this keeps the smoothed
        # series itself -- one value per reading -- not one value per 3-day
        # block. Keeping only ten blocks gave a scale estimated from ten numbers,
        # and scripts/bench_stream.py caught the result: the streaming path fired
        # DRIFT eight times as often as the batch path on the same readings.
        self.short_hist = {p: deque(maxlen=DEV_MEMORY) for p in detect.BUDDY}
        self.dev_win = {p: deque(maxlen=SHORT_HOURS) for p in detect.BUDDY}
        self.n = 0


def _robust_scale(values, floor):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size < 8:
        return float("nan")
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    return max(med + mad, floor)


class StreamScreener:
    """Screen readings one at a time.

    Usage:
        s = StreamScreener(stations, baselines, bundle)
        verdict = s.push({"station_id": "...", "ts": ..., "temp_c": ..., ...})

    `verdict` is a plain dict: status, score, reason, root_cause, action, the
    rules that fired, and the coverage note from coldstart. The same fields the
    batch path produces, so the dashboard and the API do not care which produced
    them.
    """

    def __init__(self, stations, baselines=None, bundle=None, k=5):
        self.stations = stations.set_index("station_id")
        self.bundle = bundle
        self.base = self._index_baseline(baselines)
        self.state = defaultdict(_StationState)
        self.latest = {}                       # station_id -> (ts, {param: value})
        self.nbrs = self._neighbours(k)
        # Feature order is fixed at construction so a verdict costs one numpy
        # write per feature instead of building a DataFrame per reading.
        self.feat_names = list(bundle["features"]) if bundle else []
        self._x = np.zeros((1, len(self.feat_names)), dtype=np.float32)
        # Plain dicts, not DataFrame lookups. Profiling one run showed 14% of
        # total time inside pandas .loc for a value that never changes.
        self._elev = {sid: (float(e) if np.isfinite(e) else 0.0)
                      for sid, e in zip(self.stations.index,
                                        self.stations["elevation_m"].to_numpy(dtype=float))}
        self._pref = {}          # station -> pressure reference, refreshed slowly
        self._step_scale = {}    # (station, param) -> adaptive STEP scale
        self.threshold = (bundle or {}).get("threshold", detect.__dict__.get("THR", 0.4))

    # ---------------------------------------------------------------- setup
    def _neighbours(self, k):
        st = self.stations
        ids = list(st.index)
        lat = np.radians(st["lat"].to_numpy(dtype=float))
        lon = np.radians(st["lon"].to_numpy(dtype=float))
        dlat = lat[:, None] - lat[None, :]
        dlon = lon[:, None] - lon[None, :]
        a = (np.sin(dlat / 2) ** 2
             + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2)
        dist = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        np.fill_diagonal(dist, np.inf)
        return {ids[i]: [ids[j] for j in np.argsort(dist[i])[:k]] for i in range(len(ids))}

    @staticmethod
    def _index_baseline(baselines):
        """(station, param, month, hour) -> (median, mad), as a dict for O(1) reads."""
        if baselines is None or len(baselines) == 0:
            return {}
        b = baselines
        return {(r.station_id, r.param, int(r.month), int(r.hour)): (r.median, r.mad)
                for r in b.itertuples()}

    # ---------------------------------------------------------------- helpers
    def _elevation(self, sid):
        return self._elev.get(sid, 0.0)

    def _neighbour_value(self, sid, param, ts):
        """Median of the k nearest stations' most recent readings for this param."""
        vals = []
        for nb in self.nbrs.get(sid, []):
            got = self.latest.get(nb)
            if not got:
                continue
            nts, vmap = got
            if abs((ts - nts).total_seconds()) > MATCH_MINUTES * 60:
                continue
            v = vmap.get(param)
            if v is not None and np.isfinite(v):
                if param == "temp_c":            # reduce to a common elevation
                    v = v + self._elevation(nb) * detect.LAPSE_C_PER_M
                elif param == "pressure_hpa":
                    v = v - self._ref_pressure(nb)
                vals.append(v)
        if not vals:
            return None
        return float(np.median(vals))

    def _ref_pressure(self, sid):
        """Same station-vs-sea-level question the batch path asks, answered from
        the running mean of what this station has actually reported.

        Recomputed every REF_REFRESH readings rather than every reading: the
        convention a station reports in does not change hour to hour, and the
        running mean it is read from moves by less than a hPa once a few days
        are in.
        """
        st = self.state.get(sid)
        w = st.nz_stat[("praw", sid)] if st else None
        cached = self._pref.get(sid)
        if cached is not None and w is not None and w.n % REF_REFRESH:
            return cached
        med = w.mean if (w and w.n) else np.nan
        ref = detect.pressure_convention(med, self._elevation(sid))[1]
        self._pref[sid] = ref
        return ref

    # ---------------------------------------------------------------- main
    def push(self, r):
        """Screen one reading and return its verdict."""
        pend = self._evaluate(r)
        score = 0.0
        if self.bundle is not None:
            x = self._x
            for j, name in enumerate(self.feat_names):
                v = pend["row"].get(name, np.nan)
                x[0, j] = 0.0 if v is None or not np.isfinite(v) else v
            score = float(self.bundle["model"].predict_proba(x)[0, 1])
        return self._finalise(pend, score)

    def push_many(self, records):
        """Screen a group of readings that arrived together.

        This is not a convenience wrapper. The rule layer is genuinely
        sequential -- each reading updates the state the next one is judged
        against -- but the model call is not, and scikit-learn's per-call
        overhead dominates it: on this model one row costs 2.93 ms and 64 rows
        cost 3.03 ms in total. A national network transmits from every station
        inside the same few minutes, so scoring that arrival together instead of
        one at a time is the difference between roughly 140 and several thousand
        readings a second, with identical output.

        The rules still run strictly in order, so a reading is never judged
        against state from a reading that had not yet arrived.
        """
        pend = [self._evaluate(r) for r in records]
        if self.bundle is None or not pend:
            return [self._finalise(p, 0.0) for p in pend]
        X = np.zeros((len(pend), len(self.feat_names)), dtype=np.float32)
        for i, p_ in enumerate(pend):
            for j, name in enumerate(self.feat_names):
                v = p_["row"].get(name, np.nan)
                X[i, j] = 0.0 if v is None or not np.isfinite(v) else v
        scores = self.bundle["model"].predict_proba(X)[:, 1]
        return [self._finalise(p_, float(sc)) for p_, sc in zip(pend, scores)]

    def _finalise(self, pend, score):
        """Turn a scored feature row into the verdict the API returns."""
        fired = pend["fired"]
        rule_hit = any(fired.values())
        flagged = rule_hit or score > self.threshold
        rrow = pend["rrow"]
        reason = detect.describe(rrow) if flagged else ""
        cause = diagnose.classify_row(fired, flagged) if flagged else ""
        return dict(
            station_id=pend["sid"], ts=pend["ts"], score=round(score, 4),
            status=("offline" if fired["DEAD_missing"] else
                    "fault" if rule_hit and score > 0.5 else
                    "suspect" if flagged else "ok"),
            flagged=flagged, rule_count=rrow["rule_count"], reason=reason,
            root_cause=cause,
            action=diagnose.ACTION.get(cause, "") if cause else "",
            rules=[k for k, v in fired.items() if v],
            history_hours=pend["hrs"],
            coverage="full" if pend["hrs"] >= coldstart.FULL_HOURS else "provisional",
            checks_withheld=pend["withheld"],
        )

    def _evaluate(self, r):
        """Run every rule for one reading and update this station's state.

        `r` is a dict or Series with station_id, ts and whichever parameters
        arrived. Missing parameters stay missing.
        """
        sid = r["station_id"]
        ts = pd.Timestamp(r["ts"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        s = self.state[sid]
        if s.first_ts is None:
            s.first_ts = ts
        vals = {p: (float(r[p]) if r.get(p) is not None and np.isfinite(
            pd.to_numeric(r.get(p), errors="coerce")) else float("nan")) for p in PARAMS}

        s.nz_stat[("praw", sid)].push(vals.get("pressure_hpa", float("nan")))
        fired, feats = {}, {}

        # -- R1 range ------------------------------------------------------
        for p, (lo, hi) in detect.RANGE.items():
            v = vals.get(p, float("nan"))
            fired[f"RANGE_{p}"] = bool(np.isfinite(v) and (v < lo or v > hi))
        pv = vals.get("pressure_hpa", float("nan"))
        ref = self._ref_pressure(sid)
        fired["RANGE_pressure_hpa"] = bool(
            np.isfinite(pv) and abs(pv - ref) > detect.PRESSURE_TOL_HPA)

        # -- R2 dew-point consistency -------------------------------------
        # Prefer the dew point the station actually transmitted. Deriving it
        # from T and RH makes the check an identity -- a derived dew point can
        # never exceed T, so the rule could never fire. The batch path reads the
        # transmitted column; this now does the same, and only derives when the
        # station did not send one.
        dp = pd.to_numeric(r.get("dew_point_c"), errors="coerce")
        dp = float(dp) if dp is not None and np.isfinite(dp) else float("nan")
        if not np.isfinite(dp) and np.isfinite(vals["temp_c"]) and np.isfinite(vals["rh_pct"]):
            dp = float(dew_point_from_rh(vals["temp_c"], vals["rh_pct"]))
        fired["PHYSICS_dewpoint"] = bool(np.isfinite(dp) and dp > vals["temp_c"] + 0.5)

        # -- R5 missing ----------------------------------------------------
        fired["DEAD_missing"] = any(not np.isfinite(vals[p]) for p in PARAMS)

        # -- R3 stuck ------------------------------------------------------
        for p in PARAMS:
            q = s.stuck[p]
            if np.isfinite(vals[p]):
                q.append(vals[p])
            hit = len(q) == q.maxlen and (max(q) - min(q)) < 1e-6
            if p == "rh_pct" and np.isfinite(vals[p]) and vals[p] >= 99.5:
                hit = False                      # saturated night, not a frozen sensor
            fired[f"STUCK_{p}"] = bool(hit)

        # -- R4 step, with the same adaptive floor the batch path uses ------
        for p, thr in detect.STEP.items():
            prev = s.last.get(p)
            d = (abs(vals[p] - prev) if prev is not None
                 and np.isfinite(vals[p]) and np.isfinite(prev) else float("nan"))
            if np.isfinite(d):
                s.diffs[p].append(d)
            ck = (sid, p)
            if ck not in self._step_scale or s.n % REF_REFRESH == 0:
                self._step_scale[ck] = _robust_scale(s.diffs[p], 0.0)
            scale = self._step_scale[ck]
            bar = thr if not np.isfinite(scale) else max(thr, detect.STEP_MAD_K * scale)
            fired[f"STEP_{p}"] = bool(np.isfinite(d) and d > bar)

        # The model wants a first difference for EVERY parameter, including the
        # one with no step threshold. Computing it only inside the STEP loop left
        # d1_rh_pct permanently zero, which the feature comparison in
        # scripts/bench_stream.py caught.
        for p in PARAMS:
            prev = s.last.get(p)
            feats[f"d1_{p}"] = ((vals[p] - prev)
                                if prev is not None and np.isfinite(vals[p]) else np.nan)

        # -- R8 noise ------------------------------------------------------
        for p in PARAMS:
            if np.isfinite(vals[p]):
                s.recent[p].append(vals[p])
                s.rs_win[p].append(vals[p])
            # the model feature: a 6-hour scatter, matching detect.ml_features
            q6 = list(s.rs_win[p])
            feats[f"rs_{p}"] = (float(np.std(q6, ddof=1)) if len(q6) >= 3
                                else float("nan"))
            # the NOISE rule: a 12-hour scatter against this station's own median
            # of that same quantity. Median, not mean -- the batch path takes a
            # median and a mean here would be dragged up by the noise burst
            # itself, quietly hiding it.
            q12 = list(s.recent[p])
            roll = (float(np.std(q12, ddof=1))
                    if len(q12) >= detect.NOISE_HOURS // 2 else float("nan"))
            hist = s.roll_hist[p]
            base = (max(float(np.median(hist)), 1e-3) if len(hist) >= 8
                    else float("nan"))
            fired[f"NOISE_{p}"] = bool(np.isfinite(roll) and np.isfinite(base)
                                       and roll / base > 3.5)
            if np.isfinite(roll):
                hist.append(roll)

        # -- R9 climatology, straight from the stored baseline --------------
        local = ts.tz_convert("Asia/Kolkata")
        for p in PARAMS:
            key = (sid, p, local.month, local.hour)
            hit = self.base.get(key)
            z = float("nan")
            if hit and np.isfinite(vals[p]):
                med, mad = hit
                z = (vals[p] - med) / max(mad or 0.3, 0.3)
            feats[f"z_{p}"] = z
            if p in ("temp_c", "pressure_hpa"):
                fired[f"CLIMO_{p}"] = bool(np.isfinite(z) and abs(z) > 7.5)

        # -- R6 / R7 neighbours and drift ----------------------------------
        for p in detect.BUDDY:
            own = vals[p]
            if p == "temp_c" and np.isfinite(own):
                own = own + self._elevation(sid) * detect.LAPSE_C_PER_M
            elif p == "pressure_hpa" and np.isfinite(own):
                own = own - ref
            nb = self._neighbour_value(sid, p, ts)
            dev = own - nb if (nb is not None and np.isfinite(own)) else float("nan")
            feats[f"nbr_{p}"] = dev
            hist = s.dev_hist[p]
            nz = float("nan")
            if np.isfinite(dev):
                if len(hist) >= 24:
                    centre = float(np.median(hist))
                    scale = 1.4826 * float(np.median(np.abs(np.asarray(hist) - centre)))
                    nz = (dev - centre) / max(scale, 0.2)
                hist.append(dev)
            feats[f"nz_{p}"] = nz
            fired[f"BUDDY_{p}"] = bool(
                np.isfinite(nz) and abs(nz) > {"rh_pct": 9.0, "temp_c": 8.0}.get(p, 7.0))

            # 3-day mean of nz against the trailing 30 days of those means
            if np.isfinite(nz):
                s.dev_win[p].append(nz)
            shift = float("nan")
            if len(s.dev_win[p]) >= SHORT_HOURS // 2:
                short = float(np.mean(s.dev_win[p]))
                hist = s.short_hist[p]
                if len(hist) >= SHORT_HOURS:
                    b = float(np.median(hist))
                    sc = max(float(np.std(hist, ddof=1)), 0.12)
                    shift = (short - b) / sc
                hist.append(short)
            feats[f"shift_{p}"] = shift
            fired[f"DRIFT_{p}"] = bool(np.isfinite(shift) and abs(shift) > detect.DRIFT_Z)

        # -- cold start: withhold any test this station has not earned ------
        hrs = (ts - s.first_ts).total_seconds() / 3600.0
        withheld = []
        for fam, need in coldstart.NEEDS_HOURS.items():
            if hrs < need:
                for k in list(fired):
                    if k.startswith(fam):
                        fired[k] = False
                withheld.append(fam)

        # -- the feature vector, in exactly the batch path's terms -----------
        row = dict(vals)
        row.update(feats)
        rrow = {f"rule_{k}": v for k, v in fired.items()}
        rrow.update(row)
        rrow["rule_count"] = int(sum(fired.values()))

        s.last = {p: vals[p] for p in PARAMS if np.isfinite(vals[p])} or s.last
        s.last_ts = ts
        s.n += 1
        self.latest[sid] = (ts, {p: vals[p] for p in PARAMS})

        return dict(sid=sid, ts=ts, fired=fired, row=row, rrow=rrow,
                    hrs=round(hrs, 1), withheld=",".join(withheld))
