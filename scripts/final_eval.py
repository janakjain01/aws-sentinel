"""Definitive evaluation: rules, model, and the hybrid -- all on stations the
model never saw during training."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import faults

ROOT = os.path.join(os.path.dirname(__file__), "..")
t0 = time.time()
d = pd.read_pickle(os.path.join(ROOT, "data", "detected.pkl"))
labels = pd.read_pickle(os.path.join(ROOT, "data", "labels.pkl"))
y, ftype = faults.point_labels(d, labels)
d["_y"] = y.to_numpy(); d["_ft"] = ftype.to_numpy()

FEATS = ([c for c in d.columns if c.startswith(("z_", "nz_", "nbr_", "d1_", "rs_", "shift_"))]
         + ["iso_score"])
sids = np.array(sorted(d["station_id"].unique()))
rng = np.random.default_rng(3); rng.shuffle(sids)
cut = int(len(sids) * 0.7)
train_ids, test_ids = set(sids[:cut]), set(sids[cut:])
tr, te = d[d.station_id.isin(train_ids)], d[d.station_id.isin(test_ids)].copy()

X = lambda f: np.nan_to_num(f[FEATS].to_numpy(dtype=np.float32), nan=0., posinf=0., neginf=0.)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                     l2_regularization=1.0, random_state=0).fit(X(tr), tr["_y"])
te["ml"] = clf.predict_proba(X(te))[:, 1] > 0.4
te["rules"] = te["rule_count"] > 0
te["hybrid"] = te["ml"] | te["rules"]
print(f"model trained on {len(train_ids)} stations, evaluated on {len(test_ids)}  [{time.time()-t0:.0f}s]")

yte = te["_y"].to_numpy()
def prf(yp):
    tp=int((yte&yp).sum()); fp=int((~yte&yp).sum()); fn=int((yte&~yp).sum())
    p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
    return dict(precision=round(p,4), recall=round(r,4),
                f1=round(2*p*r/(p+r),4) if p+r else 0.0, tp=tp, fp=fp, fn=fn)

res = {k: prf(te[k].to_numpy()) for k in ("rules", "ml", "hybrid")}
print("\n=== POINT LEVEL (held-out stations) ===")
for k, v in res.items():
    print(f"  {k:8s} P={v['precision']:.3f}  R={v['recall']:.3f}  F1={v['f1']:.3f}")

# false-alarm rate is what an operator actually feels
clean = int((~yte).sum())
print("\n=== FALSE ALARM RATE (per 1,000 clean readings) ===")
for k, v in res.items():
    print(f"  {k:8s} {1000*v['fp']/clean:6.1f}")

print("\n=== EVENT LEVEL (held-out stations) ===")
lab = labels[labels.station_id.isin(test_ids)]
ev_rows = []
for r in lab.itertuples():
    sel = (te["station_id"]==r.station_id)&(te["ts"]>=r.start_ts)&(te["ts"]<=r.end_ts)
    ev_rows.append(dict(fault_type=r.fault_type,
                        **{k: bool(te.loc[sel,k].any()) for k in ("rules","ml","hybrid")}))
ev = pd.DataFrame(ev_rows)
tab = ev.groupby("fault_type")[["rules","ml","hybrid"]].mean().round(3)
tab["n"] = ev.groupby("fault_type").size()
print(tab.to_string())
overall = {k: round(float(ev[k].mean()),4) for k in ("rules","ml","hybrid")}
print("\n  OVERALL:", {k: f"{v:.1%}" for k,v in overall.items()}, f" (n={len(ev)} events)")

by_type_pt = {}
for ft in faults.FAULT_TYPES:
    sel = te["_ft"].to_numpy()==ft
    if sel.sum()==0: continue
    by_type_pt[ft] = {k: round(float(te.loc[sel,k].mean()),4) for k in ("rules","ml","hybrid")}
    by_type_pt[ft]["points"] = int(sel.sum())

json.dump(dict(point_level=res, event_level_by_type=tab.to_dict(),
               event_level_overall=overall, n_events=int(len(ev)),
               point_recall_by_type=by_type_pt,
               false_alarms_per_1000={k: round(1000*v["fp"]/clean,2) for k,v in res.items()},
               n_train_stations=len(train_ids), n_test_stations=len(test_ids),
               n_features=len(FEATS), n_rows_test=int(len(te))),
          open(os.path.join(ROOT,"data","final_metrics.json"),"w"), indent=2)
print(f"\ndone in {time.time()-t0:.0f}s")
