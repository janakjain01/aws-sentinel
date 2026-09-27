"""Fault injection -- the ground truth engine.

This is the scientific core of the project. We take the clean series and break
it in the ways real AWS sensors actually break, recording exactly where. That
gives us labelled data, which is what lets us report precision/recall instead of
claiming "it seems to work".

Fault taxonomy follows the WMO / MADIS categories for automatic station QC:
  STUCK          sensor freezes, reports the same value indefinitely
  SPIKE          isolated physically implausible jump
  DRIFT          slow calibration loss accumulating over days or weeks
  DEAD           no data at all (comms loss, power failure)
  INCONSISTENT   individual values look fine, but violate a physical relation
  NOISE          variance explosion (loose wiring, EMI)
"""
import numpy as np
import pandas as pd

FAULT_TYPES = ["STUCK", "SPIKE", "DRIFT", "DEAD", "INCONSISTENT", "NOISE"]

# per-parameter injection magnitudes, in the parameter's own units
MAGNITUDE = {
    "temp_c":        dict(spike=(8.0, 22.0),  drift=(3.0, 9.0),   noise=3.5),
    "rh_pct":        dict(spike=(25.0, 55.0), drift=(10.0, 30.0), noise=12.0),
    "pressure_hpa":  dict(spike=(6.0, 20.0),  drift=(3.0, 12.0),  noise=4.0),
}
PARAMS = list(MAGNITUDE)


def inject(df, rng, n_events=6):
    """Break one station's series. Returns (faulty_df, labels_df).

    df must be a single station's observations, time-ordered.
    """
    out = df.copy().reset_index(drop=True)
    n = len(out)
    labels = []

    for _ in range(n_events):
        ftype = rng.choice(FAULT_TYPES)
        param = str(rng.choice(PARAMS))
        mag = MAGNITUDE[param]

        if ftype == "SPIKE":
            dur = int(rng.integers(1, 4))
        elif ftype == "DRIFT":
            dur = int(rng.integers(24 * 3, 24 * 14))     # 3-14 days
        elif ftype == "DEAD":
            dur = int(rng.integers(6, 24 * 3))
        else:
            dur = int(rng.integers(8, 24 * 5))

        start = int(rng.integers(0, max(1, n - dur - 1)))
        sl = slice(start, start + dur)
        seg = out.loc[sl, param].to_numpy(dtype=float)
        if len(seg) == 0:
            continue

        if ftype == "STUCK":
            out.loc[sl, param] = seg[0]

        elif ftype == "SPIKE":
            lo, hi = mag["spike"]
            sign = 1.0 if rng.random() < 0.5 else -1.0
            out.loc[sl, param] = seg + sign * rng.uniform(lo, hi)

        elif ftype == "DRIFT":
            lo, hi = mag["drift"]
            sign = 1.0 if rng.random() < 0.5 else -1.0
            ramp = np.linspace(0, sign * rng.uniform(lo, hi), len(seg))
            out.loc[sl, param] = seg + ramp

        elif ftype == "DEAD":
            for p in PARAMS + ["dew_point_c"]:
                out.loc[sl, p] = np.nan
            param = "ALL"

        elif ftype == "NOISE":
            out.loc[sl, param] = seg + rng.normal(0, mag["noise"], len(seg))

        elif ftype == "INCONSISTENT":
            # values individually plausible, but the physics is broken:
            # dew point pushed above air temperature (supersaturation)
            t = out.loc[sl, "temp_c"].to_numpy(dtype=float)
            out.loc[sl, "dew_point_c"] = t + rng.uniform(1.5, 6.0)
            param = "dew_point_c"

        labels.append(dict(
            station_id=out.loc[start, "station_id"],
            start_ts=out.loc[start, "ts"],
            end_ts=out.loc[min(start + dur - 1, n - 1), "ts"],
            fault_type=ftype,
            param=param,
            n_points=int(dur),
        ))

    # clip only where a clip is physically meaningful; faults may legitimately
    # push a value out of range -- that is what the range check is there to catch
    out["rh_pct"] = out["rh_pct"].clip(-20, 130)
    return out, pd.DataFrame(labels)


def point_labels(obs, labels):
    """Expand event-level labels into a boolean per-row fault mask."""
    mask = pd.Series(False, index=obs.index)
    ftype = pd.Series("", index=obs.index)
    ts = pd.to_datetime(obs["ts"])
    for r in labels.itertuples():
        sel = (obs["station_id"] == r.station_id) & (ts >= r.start_ts) & (ts <= r.end_ts)
        mask |= sel
        ftype = ftype.mask(sel & (ftype == ""), r.fault_type)
    return mask, ftype


def inject_compound(df, rng, n_events=2):
    """Injects compound/cascading overlapping faults into a station's series.
    
    Examples:
    - DRIFT + NOISE on the same parameter
    - STUCK on one parameter while another has SPIKE
    - Cascading/correlated faults
    """
    out = df.copy().reset_index(drop=True)
    n = len(out)
    labels = []
    
    for _ in range(n_events):
        # Choose two random fault types and parameters
        ftype1 = rng.choice(FAULT_TYPES)
        ftype2 = rng.choice(FAULT_TYPES)
        param1 = str(rng.choice(PARAMS))
        param2 = str(rng.choice(PARAMS))
        
        # Decide duration - overlapping
        dur = int(rng.integers(24 * 2, 24 * 7))
        start = int(rng.integers(0, max(1, n - dur - 1)))
        sl = slice(start, start + dur)
        
        for ftype, param in [(ftype1, param1), (ftype2, param2)]:
            mag = MAGNITUDE.get(param, MAGNITUDE["temp_c"])
            seg = out.loc[sl, param].to_numpy(dtype=float)
            if len(seg) == 0:
                continue
                
            if ftype == "STUCK":
                out.loc[sl, param] = seg[0]
            elif ftype == "SPIKE":
                lo, hi = mag["spike"]
                sign = 1.0 if rng.random() < 0.5 else -1.0
                out.loc[sl, param] = seg + sign * rng.uniform(lo, hi)
            elif ftype == "DRIFT":
                lo, hi = mag["drift"]
                sign = 1.0 if rng.random() < 0.5 else -1.0
                ramp = np.linspace(0, sign * rng.uniform(lo, hi), len(seg))
                out.loc[sl, param] = seg + ramp
            elif ftype == "DEAD":
                for p in PARAMS + ["dew_point_c"]:
                    out.loc[sl, p] = np.nan
                param = "ALL"
            elif ftype == "NOISE":
                out.loc[sl, param] = seg + rng.normal(0, mag["noise"], len(seg))
            elif ftype == "INCONSISTENT":
                t = out.loc[sl, "temp_c"].to_numpy(dtype=float)
                out.loc[sl, "dew_point_c"] = t + rng.uniform(1.5, 6.0)
                param = "dew_point_c"
                
        labels.append(dict(
            station_id=out.loc[start, "station_id"],
            start_ts=out.loc[start, "ts"],
            end_ts=out.loc[min(start + dur - 1, n - 1), "ts"],
            fault_type=f"{ftype1}+{ftype2}",
            param=f"{param1}+{param2}" if param1 != param2 else param1,
            n_points=int(dur),
        ))
        
    out["rh_pct"] = out["rh_pct"].clip(-20, 130)
    return out, pd.DataFrame(labels)


def inject_regional(stations_df, dfs, rng, n_events=1):
    """Simulates a regional power outage affecting 3+ nearby stations simultaneously."""
    if len(dfs) < 3:
        return dfs, pd.DataFrame()
        
    out_dfs = {}
    for k, v in dfs.items() if isinstance(dfs, dict) else enumerate(dfs):
        out_dfs[k] = v.copy()
        
    all_labels = []
    
    keys = list(out_dfs.keys())
    sample_df = out_dfs[keys[0]]
    n = len(sample_df)
    
    for _ in range(n_events):
        dur = int(rng.integers(12, 24 * 3))
        start = int(rng.integers(0, max(1, n - dur - 1)))
        
        target_stations = rng.choice(keys, size=min(3, len(keys)), replace=False)
        
        for st_id in target_stations:
            df = out_dfs[st_id].reset_index(drop=True)
            sl = slice(start, start + dur)
            
            for p in PARAMS + ["dew_point_c"]:
                if p in df.columns:
                    df.loc[sl, p] = np.nan
                
            out_dfs[st_id] = df
            
            all_labels.append(dict(
                station_id=df.loc[start, "station_id"] if "station_id" in df.columns else st_id,
                start_ts=df.loc[start, "ts"] if "ts" in df.columns else None,
                end_ts=df.loc[min(start + dur - 1, len(df) - 1), "ts"] if "ts" in df.columns else None,
                fault_type="DEAD (Regional)",
                param="ALL",
                n_points=int(dur),
            ))
            
    # return in same format as received
    if isinstance(dfs, list):
        out_dfs = [out_dfs[i] for i in range(len(dfs))]
        
    return out_dfs, pd.DataFrame(all_labels)
