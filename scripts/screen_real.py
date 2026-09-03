"""Screen the REAL archive and report what can honestly be concluded from it.

Run scripts/ingest_isd.py first.

    python scripts/screen_real.py

There are no fault labels here, so this deliberately does not print an accuracy.
What it prints instead is the set of things real data can settle and synthetic
data never can:

  1. FLAG RATE          what share of genuine observations we would flag. On a
                        mostly-healthy network this is the false-alarm rate, and
                        it is the number that decides whether an operator would
                        keep the system switched on.
  2. NEIGHBOUR PREMISE  the buddy check assumes nearby stations move together.
                        We claim 0.73 under 150 km on synthetic data. This
                        measures it on real weather, and if it does not hold the
                        third test is built on sand.
  3. PHYSICS PREMISE    how often dew point exceeds air temperature in a real
                        archive. Here both are measured by separate instruments,
                        so every violation is a genuine sensor disagreement.
  4. MISSING DATA       the one piece of real ground truth we get for free: a
                        gap is a gap. This is a true positive rate for DEAD.
  5. WORST STATIONS     ranked candidates a human can eyeball. Unlabelled, so
                        they are findings to investigate, not confirmed faults.
"""
import os, sys, json
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
import db, detect, baselines as bl, engine, model as mdl

ROOT = os.path.join(os.path.dirname(__file__), "..")
DB = os.path.join(ROOT, "data", "real.db")
OUT = os.path.join(ROOT, "data", "real_metrics.json")


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    return 2 * r * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 +
                                     np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


def neighbour_premise(obs, stations, max_km=150, param="temp_c"):
    """Do nearby real stations actually move together? The buddy check assumes so."""
    wide = obs.pivot_table(index="ts", columns="station_id", values=param)
    wide = wide.loc[:, wide.notna().mean() > 0.5]
    if wide.shape[1] < 3:
        return None
    meta = stations.set_index("station_id")
    ids = [s for s in wide.columns if s in meta.index]
    near, far = [], []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            pair = wide[[a, b]].dropna()
            if len(pair) < 24 * 30:
                continue
            c = pair[a].corr(pair[b])
            if not np.isfinite(c):
                continue
            d = haversine_km(meta.loc[a, "lat"], meta.loc[a, "lon"],
                             meta.loc[b, "lat"], meta.loc[b, "lon"])
            (near if d <= max_km else far).append(c)
    return dict(n_near=len(near), n_far=len(far),
                median_near=round(float(np.median(near)), 3) if near else None,
                median_far=round(float(np.median(far)), 3) if far else None)


def main():
    if not os.path.exists(DB):
        sys.exit("data/real.db not found - run scripts/ingest_isd.py first")
    con = db.connect(DB)
    stations = pd.read_sql_query("SELECT * FROM stations", con)
    obs = pd.read_sql_query("SELECT * FROM observations ORDER BY station_id, ts", con)
    obs["ts"] = pd.to_datetime(obs["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
    print(f"{len(stations)} stations, {len(obs):,} hourly rows, "
          f"{obs['ts'].min():%d %b %Y} to {obs['ts'].max():%d %b %Y}\n")

    # ---- 4. missing data: the only real ground truth in the file -------------
    gaps = obs["temp_c"].isna()
    print(f"4  MISSING DATA   {gaps.mean():.2%} of hours have no temperature at all")

    # ---- baselines and a full screening pass --------------------------------
    base = bl.build(obs)
    bundle = mdl.load()
    scr = engine.screen(obs, stations, base, bundle)

    # ---- 1. flag rate --------------------------------------------------------
    # Split by layer. The rules and the model can disagree violently on real
    # data, and if they do that is the finding -- a model trained on one
    # distribution and applied to another is the classic way to get a plausible
    # looking system that flags most of a healthy network.
    rate = scr["flagged"].mean()
    r_rate = scr["flag_rule"].mean()
    m_rate = scr["flag_model"].mean()
    # "rule_count" is a tally column, not a rule. Excluding it is not cosmetic:
    # summing it silently invents a rule that fires more than any real one.
    rule_cols = [c for c in scr.columns
                 if c.startswith("rule_") and c != "rule_count"
                 and scr[c].dtype == bool or (c.startswith("rule_") and c != "rule_count")]
    fired = Counter()
    for c in dict.fromkeys(rule_cols):
        try:
            n = int(scr[c].fillna(False).astype(bool).sum())
        except (TypeError, ValueError):
            continue
        if n:
            fired[c.replace("rule_", "")] = n
    print(f"\n1  FLAG RATE      {rate:.2%} overall "
          f"({int(scr['flagged'].sum()):,} of {len(scr):,})")
    print(f"                  rules  {r_rate:.2%}      model  {m_rate:.2%}")
    if m_rate > 0.10:
        print("                  ^ the model is flagging a large share of a real archive.")
        print("                    It was trained on the synthetic build; that is a")
        print("                    transfer failure, not a fault rate. Report the RULE")
        print("                    number and retrain before quoting the model.")
    print("   by rule:")
    for k, v in fired.most_common(12):
        print(f"     {k:<28} {v:>8,}  ({v/len(scr):.2%})")

    # ---- gap-adjacency check -------------------------------------------------
    # A step rule compares a reading with the row before it. After reindexing to
    # a strict hourly grid, the row before may be many hours earlier, so a normal
    # day's warming reads as an implausible one-hour jump. Real archives are full
    # of gaps; synthetic ones are not, which is why this never showed up before.
    d = scr.sort_values(["station_id", "ts"]).copy()
    d["gap_h"] = d.groupby("station_id")["ts"].diff().dt.total_seconds() / 3600.0
    step_cols = [c for c in d.columns if c.startswith("rule_STEP_")]
    if step_cols:
        step_any = d[step_cols].fillna(False).astype(bool).any(axis=1)
        after_gap = (d["gap_h"] > 1.5) & step_any
        if step_any.sum():
            print(f"\n   step rules fired {int(step_any.sum()):,} times, of which "
                  f"{int(after_gap.sum()):,} ({after_gap.sum()/max(step_any.sum(),1):.0%}) "
                  f"were across a data gap")
            print("   -- those are not one-hour jumps and should not count as spikes")

    # ---- 3. physics premise --------------------------------------------------
    dp = scr.get("rule_PHYSICS_dewpoint")
    n_dp = int(dp.fillna(False).sum()) if dp is not None else 0
    both = obs[["temp_c", "dew_point_c"]].dropna()
    raw_viol = (both["dew_point_c"] > both["temp_c"]).mean() if len(both) else float("nan")
    print(f"\n3  PHYSICS        dew point above air temperature in {raw_viol:.3%} of "
          f"hours where both were reported")
    print(f"   the rule fired {n_dp:,} times "
          f"({n_dp/len(scr):.3%} of all rows) -- both instruments are independent here")

    # ---- 2. neighbour premise -----------------------------------------------
    prem = neighbour_premise(obs, stations)
    if prem:
        print(f"\n2  NEIGHBOURS     median correlation under 150 km: {prem['median_near']}"
              f"  ({prem['n_near']:,} pairs)")
        print(f"                  beyond 150 km:              {prem['median_far']}"
              f"  ({prem['n_far']:,} pairs)")
        print("                  synthetic build claims 0.73 under 150 km")
    else:
        print("\n2  NEIGHBOURS     too few overlapping stations to measure")

    # ---- 5. worst stations ---------------------------------------------------
    per = (scr.groupby("station_id")
              .agg(rows=("flagged", "size"), flagged=("flagged", "sum")))
    per["share"] = per["flagged"] / per["rows"]
    per = per.merge(stations.set_index("station_id")[["name"]], left_index=True,
                    right_index=True, how="left")
    worst = per.sort_values("share", ascending=False).head(12)
    print("\n5  WORST STATIONS  (candidates to investigate, NOT confirmed faults)")
    for sid, r in worst.iterrows():
        top = scr[(scr["station_id"] == sid) & scr["flagged"]]
        reason = top["reason"].dropna()
        reason = reason[reason != ""].iloc[0] if len(reason[reason != ""]) else ""
        print(f"     {r['name'][:26]:<27} {r['share']:>6.1%}   {reason[:58]}")

    out = dict(n_stations=int(len(stations)), n_rows=int(len(obs)),
               missing_share=round(float(gaps.mean()), 4),
               flag_rate=round(float(rate), 4),
               dewpoint_violation_share=round(float(raw_viol), 6),
               rules_fired=dict(fired), neighbour_premise=prem)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}")
    print("\nNo accuracy figure is printed, and none should be quoted: this archive")
    print("has no fault labels. Flag rate, the two premise checks and the missing-data")
    print("share are what this data can actually support.")


if __name__ == "__main__":
    main()
