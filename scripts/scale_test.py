"""How many stations can one process actually hold?

    python scripts/scale_test.py --stations 250 500 1000 2000

The deck says the network is 200-plus AWS and that the design should reach a
national rollout. That is a claim about cost, and cost claims should be
measured. This replicates the real 156-station build up to N synthetic stations
-- same schema, same rules, same model -- and times the screening path at each
size, so the answer is a curve rather than an assurance.

Two costs are separated, because they scale differently:

  BATCH    one screening pass over a 45-day window for the whole network. This
           is the nightly quality-control job. It is O(N) in stations except
           for the neighbour join, which is O(N log N) through the KD-style
           nearest-neighbour lookup.
  STREAM   time to a verdict for ONE reading as it arrives, which is what a
           live network experiences. It should be flat in N: the per-reading
           work touches one station's state and its five neighbours, and
           nothing else.

If STREAM stays flat while BATCH grows, the architecture scales by adding
processes; if STREAM grows, it does not, and we would have to say so.
"""
import argparse, os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import db, baselines as bl, engine, model as mdl, stream

ROOT = os.path.join(os.path.dirname(__file__), "..")


def replicate(stations, obs, n_target, rng):
    """Grow the network to n_target by cloning real stations to new positions.

    Each clone keeps its source station's weather but is placed at a fresh
    location with a small elevation change, so the neighbour graph is genuinely
    different rather than a set of duplicates sitting on top of each other.
    Values are perturbed by a fraction of each parameter's own scatter -- enough
    that the statistics are not identical, small enough that it is still
    realistic weather.
    """
    base_n = len(stations)
    reps = int(np.ceil(n_target / base_n))
    s_all, o_all = [stations], [obs]
    scat = {p: float(obs[p].std()) for p in ("temp_c", "rh_pct", "pressure_hpa")}
    for k in range(1, reps):
        s = stations.copy()
        s["station_id"] = s["station_id"] + f"-C{k}"
        s["name"] = s["name"] + f" #{k+1}"
        s["lat"] = s["lat"] + rng.normal(0, 1.2, len(s))
        s["lon"] = s["lon"] + rng.normal(0, 1.2, len(s))
        s["elevation_m"] = (s["elevation_m"] + rng.normal(0, 40, len(s))).clip(lower=1)
        o = obs.copy()
        o["station_id"] = o["station_id"] + f"-C{k}"
        for p, sd in scat.items():
            o[p] = o[p] + rng.normal(0, 0.05 * sd, len(o))
        s_all.append(s); o_all.append(o)
    S = pd.concat(s_all, ignore_index=True).head(n_target)
    keep = set(S["station_id"])
    O = pd.concat(o_all, ignore_index=True)
    return S, O[O.station_id.isin(keep)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "aws.db"))
    ap.add_argument("--stations", type=int, nargs="+", default=[156, 500, 1000, 2000])
    ap.add_argument("--hours", type=int, default=1080, help="window length (45 days)")
    ap.add_argument("--stream-samples", type=int, default=400)
    a = ap.parse_args()

    con = db.connect(a.db)
    st0 = pd.read_sql_query("SELECT * FROM stations", con)
    obs0 = pd.read_sql_query("SELECT * FROM observations ORDER BY ts", con)
    obs0["ts"] = pd.to_datetime(obs0["ts"], format="mixed", utc=True)
    cut = obs0["ts"].min() + pd.Timedelta(hours=a.hours)
    obs0 = obs0[obs0["ts"] <= cut].reset_index(drop=True)
    bundle = mdl.load()
    rng = np.random.default_rng(7)
    print(f"source: {len(st0)} stations, {len(obs0):,} readings over {a.hours} h\n")
    print(f"{'stations':>9} {'readings':>12} {'batch s':>9} {'us/reading':>11} "
          f"{'RSS MB':>8} {'stream ms':>10} {'/s per core':>12}")

    rows = []
    for n in a.stations:
        S, O = replicate(st0, obs0, n, rng)
        base = bl.build(O)
        t = time.perf_counter()
        scr = engine.screen(O, S, base, bundle)
        t_batch = time.perf_counter() - t

        sc = stream.StreamScreener(S, base, bundle)
        recs = O.sort_values("ts").head(a.stream_samples * 4).to_dict("records")
        for r in recs[:a.stream_samples * 3]:
            sc.push(r)                                   # warm the state up
        lat = []
        for r in recs[a.stream_samples * 3:]:
            t = time.perf_counter(); sc.push(r); lat.append((time.perf_counter() - t) * 1e3)
        med = float(np.median(lat)) if lat else float("nan")

        rss = 0.0
        try:
            with open("/proc/self/status") as fh:
                for ln in fh:
                    if ln.startswith("VmRSS:"):
                        rss = float(ln.split()[1]) / 1024.0
        except OSError:
            pass
        print(f"{n:>9,} {len(O):>12,} {t_batch:>9.1f} {1e6*t_batch/len(O):>11.1f} "
              f"{rss:>8.0f} {med:>10.2f} {1000/med if med else 0:>12,.0f}")
        rows.append(dict(stations=n, readings=int(len(O)),
                         batch_seconds=round(t_batch, 2),
                         microseconds_per_reading=round(1e6 * t_batch / len(O), 1),
                         rss_mb=round(rss), stream_median_ms=round(med, 3),
                         flagged_share=round(float(scr["flagged"].mean()), 4)))
        del S, O, scr, sc

    out = dict(note=("TIMING ONLY. The flagged_share column rises with N because the "
                     "cloned stations are placed at random positions, so their "
                     "neighbour relationships are fabricated and the buddy and drift "
                     "checks fire on that, not on faults. It is an artefact of the "
                     "replication and must never be quoted as a flag rate. The work "
                     "done per reading is the same either way, which is what the "
                     "timings measure."),
               rows=rows)
    json.dump(out, open(os.path.join(ROOT, "data", "scale_metrics.json"), "w"), indent=2)
    print("\nwrote data/scale_metrics.json")
    print("Read the two rightmost columns together: if per-reading streaming cost")
    print("is flat across the rows, the network scales by adding processes.")
    print("\nDo NOT read the flag rate off this run. Cloned stations sit at random")
    print("positions, so their neighbour relationships are fabricated and the buddy")
    print("and drift checks fire on that. These rows measure TIME, nothing else.")


if __name__ == "__main__":
    main()
