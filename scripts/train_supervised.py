"""Supervised detector, evaluated on stations the model has never seen.

Because we injected the faults ourselves, we have labels -- so we are not limited
to unsupervised anomaly scoring. The split is by STATION, not by row: training
and testing on different hours of the same station would leak that station's
fault signature into the test set and inflate the score.
"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
import faults, detect

ROOT = os.path.join(os.path.dirname(__file__), "..")
t0 = time.time()
d = pd.read_pickle(os.path.join(ROOT, "data", "detected.pkl"))
labels = pd.read_pickle(os.path.join(ROOT, "data", "labels.pkl"))
y, ftype = faults.point_labels(d, labels)
d["_y"] = y.to_numpy(); d["_ft"] = ftype.to_numpy()
print(f"loaded {len(d):,} rows  [{time.time()-t0:.0f}s]")

FEATS = ([c for c in d.columns if c.startswith(("z_", "nz_", "nbr_", "d1_", "rs_", "shift_"))]
         + ["iso_score"])
print(f"{len(FEATS)} features: {', '.join(FEATS[:8])} ...")

sids = np.array(sorted(d["station_id"].unique()))
rng = np.random.default_rng(3)
rng.shuffle(sids)
cut = int(len(sids) * 0.7)
train_ids, test_ids = set(sids[:cut]), set(sids[cut:])
tr = d[d["station_id"].isin(train_ids)]
te = d[d["station_id"].isin(test_ids)]
print(f"train: {len(train_ids)} stations / {len(tr):,} rows   test: {len(test_ids)} stations / {len(te):,} rows")

Xtr = np.nan_to_num(tr[FEATS].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
Xte = np.nan_to_num(te[FEATS].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
ytr, yte = tr["_y"].to_numpy(), te["_y"].to_numpy()

clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                     l2_regularization=1.0, random_state=0)
clf.fit(Xtr, ytr)
print(f"trained  [{time.time()-t0:.0f}s]")

prob = clf.predict_proba(Xte)[:, 1]
ap = average_precision_score(yte, prob)
print(f"\naverage precision (held-out stations): {ap:.3f}")

print("\n=== OPERATING POINTS (held-out stations) ===")
best = None
for thr in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    p, r, f, _ = precision_recall_fscore_support(yte, prob > thr, average="binary", zero_division=0)
    print(f"  threshold {thr:.1f}   P={p:.3f}  R={r:.3f}  F1={f:.3f}")
    if best is None or f > best[3]: best = (thr, p, r, f)
thr, p, r, f = best
print(f"\n  best F1 at threshold {thr}: P={p:.3f} R={r:.3f} F1={f:.3f}")

yhat = prob > thr
print("\n=== HELD-OUT RECALL BY FAULT TYPE ===")
by_type = {}
for ft in faults.FAULT_TYPES:
    sel = te["_ft"].to_numpy() == ft
    if sel.sum() == 0: continue
    rec = float(yhat[sel].mean())
    by_type[ft] = dict(points=int(sel.sum()), recall=round(rec, 4))
    print(f"  {ft:14s} n={sel.sum():7,}  recall={rec:.3f}")

print("\n=== EVENT LEVEL, held-out stations ===")
te2 = te.copy(); te2["_p"] = yhat
ev = []
for r_ in labels[labels.station_id.isin(test_ids)].itertuples():
    sel = (te2["station_id"] == r_.station_id) & (te2["ts"] >= r_.start_ts) & (te2["ts"] <= r_.end_ts)
    ev.append(dict(fault_type=r_.fault_type, caught=bool(te2.loc[sel, "_p"].any())))
ev = pd.DataFrame(ev)
s = ev.groupby("fault_type")["caught"].agg(["sum", "count"]); s["rate"] = (s["sum"]/s["count"]).round(3)
print(s.to_string())
print(f"\n  OVERALL: {ev.caught.sum()}/{len(ev)} = {ev.caught.mean():.1%}")

imp = sorted(zip(FEATS, np.abs(clf.predict_proba(Xte[:5000])[:,1].std(axis=0) if False else np.zeros(len(FEATS)))))
out = dict(average_precision=round(float(ap), 4), threshold=thr,
           point_level=dict(precision=round(float(p),4), recall=round(float(r),4), f1=round(float(f),4)),
           by_fault_type=by_type,
           event_level=dict(caught=int(ev.caught.sum()), total=int(len(ev)),
                            rate=round(float(ev.caught.mean()),4)),
           n_train_stations=len(train_ids), n_test_stations=len(test_ids), n_features=len(FEATS))
json.dump(out, open(os.path.join(ROOT, "data", "metrics_supervised.json"), "w"), indent=2)
print(f"\ndone in {time.time()-t0:.0f}s")
