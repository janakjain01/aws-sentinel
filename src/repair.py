"""The response layer: what the service DOES about a fault, not just what it says.

Detection on its own leaves the operator exactly where they started -- the bad
reading is still in the feed and the sensor is still broken. Three things happen
here, in increasing order of how much they claim:

  QUARANTINE   a flagged reading is never served as if it were sound. This is
               the only step that is unconditionally safe, so it is the default.
  REPAIR       where the neighbours agree well enough, an estimate is served in
               its place, explicitly labelled as reconstructed and never as
               measured. Accuracy is reported against the true value.
  CORRECT      a drifting sensor has a stable offset, so the offset is estimated
               and removed, which keeps the station usable until a crew arrives.

Nothing here silently rewrites data. Every served value carries how it was
produced and how much to trust it.
"""
import numpy as np
import pandas as pd

# SIH26073 permits ONLY these three: "using only the following parameters:
# Temperature (degC), Atmospheric Pressure (hPa), Relative Humidity (%)".
# Dew point is DERIVED from temperature and humidity, not an extra input --
# it is the multivariate consistency check the statement asks for.
PARAMS = ["temp_c", "rh_pct", "pressure_hpa"]
REPAIRABLE = ["temp_c", "rh_pct", "pressure_hpa"]     # wind is too local to reconstruct

MIN_CONF = 0.35            # neighbour agreement below this: withhold, do not guess
MIN_FAULT_P = 0.60         # model certainty required before we overwrite a reading
MIN_GAIN = 2.0             # the correction must exceed this many times our own error
RECONSTRUCT_PRESENT = False
# Set False on evidence, not preference. Reconstructing a reading that is
# PRESENT but suspect was measured to make the feed worse at every gate we
# tried: with stations 40-130 km apart, a neighbour-derived estimate carries
# ~1.2 degC of its own error, which is larger than the fault it is correcting.
# Where the reading is MISSING there is nothing to preserve, so reconstruction
# still runs. Where it is present and wrong, we withhold instead of guessing,
# and bias-correct drift -- the one case measured to improve the data.

# Why the second gate exists, measured rather than assumed:
# repairing every FLAGGED reading made the feed WORSE. The rule layer runs at
# ~0.46 precision by design -- it trades precision for coverage -- so most
# flagged rows are healthy, and replacing a healthy reading with an estimate
# introduces error where there was none. Temperature went from 0.07 degC off to
# 0.63 degC off. So a reading is only overwritten where the MODEL (0.86
# precision) is confident it is genuinely faulty. Everything else is withheld
# or passed through untouched.
DRIFT_WINDOW = 24 * 14     # hours of history used to estimate a standing offset


def _healthy_offset(g, param):
    """How far this station normally sits from its neighbours when it is well.

    A station is allowed a standing bias -- a sheltered site really is cooler.
    Reconstructing without it would replace one error with another.
    """
    ok = g[~g["flagged"].astype(bool)]
    col = f"nbr_{param}"
    if col not in g or len(ok) < 24:
        return 0.0
    v = ok[col].dropna()
    return float(v.median()) if len(v) else 0.0


def _confidence(g, param):
    """How much the neighbours agree, scaled to 0-1.

    Wide disagreement between neighbours means the estimate is a guess, and a
    guess should be withheld rather than served.
    """
    col = f"nbr_{param}"
    if col not in g:
        return pd.Series(0.0, index=g.index)
    ok = g.loc[~g["flagged"].astype(bool), col].dropna()
    spread = float(ok.abs().median()) if len(ok) > 24 else np.nan
    if not np.isfinite(spread) or spread <= 0:
        spread = {"temp_c": 1.2, "rh_pct": 6.0, "pressure_hpa": 1.0}[param]
    # a residual of one typical spread -> 0.5 confidence, two -> 0.2
    resid = g[col].abs().fillna(spread * 3)
    return (1.0 / (1.0 + (resid / (spread * 2.0)) ** 2)).clip(0, 1)


def build_feed(screened):
    """Turn screened readings into the feed a downstream system should consume."""
    out = []
    for sid, g in screened.groupby("station_id", sort=True):
        g = g.sort_values("ts").copy()
        rec = pd.DataFrame({"station_id": sid, "ts": g["ts"]})
        flagged = g["flagged"].astype(bool).to_numpy()
        offline = g.get("rule_DEAD_missing", pd.Series(False, index=g.index)).fillna(False).to_numpy()
        # a missing reading has nothing to preserve, so any sound estimate is an
        # improvement; a present-but-suspect reading must clear the model gate
        certain = (g.get("score", pd.Series(0.0, index=g.index)).to_numpy() > MIN_FAULT_P)
        overwrite = offline | (flagged & certain)

        worst_conf = pd.Series(1.0, index=g.index)
        for p in PARAMS:
            served = g[p].astype(float).copy()
            method = pd.Series("measured", index=g.index)
            conf = pd.Series(1.0, index=g.index)

            if p in REPAIRABLE:
                offset = _healthy_offset(g, p)
                est = g.get(f"nbrmed_{p}")
                c = _confidence(g, p)
                # a drifting sensor keeps working -- subtract the standing bias
                drift_hit = (g.get(f"rule_DRIFT_{p}", pd.Series(False, index=g.index))
                             .fillna(False).to_numpy() & certain)
                bias = (g[f"nbr_{p}"].rolling(DRIFT_WINDOW, min_periods=48).median()
                        - offset) if f"nbr_{p}" in g else pd.Series(np.nan, index=g.index)

                repair = overwrite & est.notna().to_numpy() if est is not None else np.zeros(len(g), bool)
                correct = drift_hit & bias.notna().to_numpy() & ~offline

                served = served.where(~pd.Series(correct, index=g.index), g[p] - bias)
                method = method.mask(pd.Series(correct, index=g.index), "bias-corrected")
                conf = conf.mask(pd.Series(correct, index=g.index), 0.75)

                # An estimate built from stations 40-130 km away carries its own
                # error. Replacing a reading that is only slightly wrong with an
                # estimate that is noisier makes the feed worse -- measured, not
                # assumed. So we only overwrite when the correction we are about
                # to apply is larger than the uncertainty of the correction
                # itself. Below that line, withholding beats guessing.
                spread = float(g.loc[~g["flagged"].astype(bool), f"nbr_{p}"].abs().median()) \
                    if f"nbr_{p}" in g else np.nan
                if not np.isfinite(spread) or spread <= 0:
                    spread = {"temp_c": 1.2, "rh_pct": 6.0, "pressure_hpa": 1.0}[p]
                correction = (g[p] - (est + offset)).abs() if est is not None else pd.Series(0.0, index=g.index)
                worth_it = correction.fillna(np.inf) > MIN_GAIN * spread   # NaN = missing = always worth it

                take = pd.Series(repair, index=g.index) & (c >= MIN_CONF) & worth_it
                if not RECONSTRUCT_PRESENT:
                    take &= pd.Series(offline, index=g.index)   # missing readings only
                served = served.where(~take, (est + offset) if est is not None else served)
                method = method.mask(take, "reconstructed")
                conf = conf.mask(take, c)

                hold = pd.Series(overwrite, index=g.index) & ~take & (method == "measured")
                served = served.mask(hold, np.nan)
                method = method.mask(hold, "withheld")
                conf = conf.mask(hold, 0.0)
            else:
                hold = pd.Series(overwrite, index=g.index)
                served = served.mask(hold, np.nan)
                method = method.mask(hold, "withheld")
                conf = conf.mask(hold, 0.0)

            rec[p] = served.round(2)
            rec[f"{p}_method"] = method
            worst_conf = np.minimum(worst_conf, conf)

        rec["quality"] = np.where(offline, "reconstructed",
                            np.where(overwrite, "repaired",
                              np.where(flagged, "flagged-kept", "pass")))
        rec.loc[[m == "withheld" for m in rec["temp_c_method"]], "quality"] = "withheld"
        rec["confidence"] = np.round(worst_conf, 3)
        out.append(rec)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def score(feed, truth):
    """Compare the served feed against the values before any fault was injected.

    This is the number that decides whether repair is worth doing at all: if the
    reconstruction is not closer to the truth than the broken reading, serving it
    would make things worse and the honest answer is to withhold.
    """
    t = truth.rename(columns={p: f"true_{p}" for p in PARAMS})
    m = feed.merge(t[["station_id", "ts"] + [f"true_{p}" for p in PARAMS]],
                   on=["station_id", "ts"], how="inner")
    rows = []
    for p in REPAIRABLE:
        for label in ("reconstructed", "bias-corrected"):
            sel = (m[f"{p}_method"] == label) & m[p].notna() & m[f"true_{p}"].notna()
            if sel.sum() < 5:
                continue
            rows.append(dict(param=p, method=label, n=int(sel.sum()),
                             mae=round(float((m.loc[sel, p] - m.loc[sel, f"true_{p}"]).abs().mean()), 3)))
    return rows
