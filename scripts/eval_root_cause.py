"""Score the ROOT-CAUSE label, not just the detection.

The headline 95.2% answers "did we catch the fault". It says nothing about
"did we name it correctly" -- and the name is what decides which part a
technician puts in the van. We can measure it, because every injected fault was
recorded with its true type before the pipeline ever ran.

    python scripts/eval_root_cause.py

Method: take every flagged reading that falls inside a known fault window, pair
the class we assigned with the class that was actually injected, and count.
Readings flagged outside any injected window are excluded -- they may be genuine
detections of something we did not plant, and we have no truth for them.

Writes data/root_cause_metrics.json so the deck and the docs can read one number
from one place rather than each carrying its own copy.
"""
import os, sys, json
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
import db

ROOT = os.path.join(os.path.dirname(__file__), "..")
DB = os.path.join(ROOT, "data", "aws.db")
OUT = os.path.join(ROOT, "data", "root_cause_metrics.json")

# Classes classify() can emit that were never an injected fault type. They are
# not wrong answers so much as different questions, and are reported separately.
NOT_AN_INJECTED_TYPE = {"OUT_OF_RANGE", "STATISTICAL"}


def main():
    con = db.connect(DB)

    v = pd.read_sql_query(
        "SELECT station_id, ts, root_cause FROM verdicts "
        "WHERE flagged = 1 AND root_cause <> ''", con)
    lab = pd.read_sql_query(
        "SELECT station_id, start_ts, end_ts, fault_type, param FROM fault_labels", con)
    if v.empty or lab.empty:
        sys.exit("no verdicts or no labels - run scripts/replay.py --once first")

    for df, cols in ((v, ["ts"]), (lab, ["start_ts", "end_ts"])):
        for c in cols:
            df[c] = pd.to_datetime(df[c], format="mixed", utc=True)

    # pair each flagged reading with the fault window it falls inside
    pairs = []
    lab_by_station = {sid: g for sid, g in lab.groupby("station_id")}
    for sid, g in v.groupby("station_id"):
        windows = lab_by_station.get(sid)
        if windows is None:
            continue
        for w in windows.itertuples():
            inside = g[(g["ts"] >= w.start_ts) & (g["ts"] <= w.end_ts)]
            for r in inside.itertuples():
                pairs.append((w.fault_type, r.root_cause))

    if not pairs:
        sys.exit("no flagged reading fell inside an injected fault window")

    truth = [t for t, _ in pairs]
    pred = [p for _, p in pairs]
    n = len(pairs)
    correct = sum(t == p for t, p in pairs)

    # confusion matrix, true class down the side
    cm = defaultdict(Counter)
    for t, p in pairs:
        cm[t][p] += 1

    per_class = {}
    for t, row in cm.items():
        tot = sum(row.values())
        per_class[t] = dict(n=tot, correct=row[t], accuracy=round(row[t] / tot, 4),
                            confused_with=dict(row.most_common()))

    # how often did we name a class that was never an injected type at all?
    off_menu = sum(1 for p in pred if p in NOT_AN_INJECTED_TYPE)

    # ---------------------------------------------------------------- report
    classes = sorted(set(truth) | set(pred))
    w = max(len(c) for c in classes) + 2
    print(f"\nRoot-cause classification, {n:,} flagged readings inside a known fault window\n")
    print(" " * w + "predicted ->")
    print(" " * w + "  ".join(f"{c[:6]:>7}" for c in classes))
    for t in sorted(cm):
        row = cm[t]
        cells = "  ".join(f"{row.get(c, 0):>7,}" for c in classes)
        print(f"{t:<{w}}{cells}   ({per_class[t]['accuracy']:.1%} correct)")

    print(f"\noverall  {correct:,} / {n:,} = {correct/n:.1%}")
    print(f"named a class that is not an injected fault type: {off_menu:,} "
          f"({off_menu/n:.1%})  -- {', '.join(sorted(NOT_AN_INJECTED_TYPE))}")
    print("\nper injected type:")
    for t in sorted(per_class, key=lambda k: -per_class[k]["accuracy"]):
        d = per_class[t]
        wrong = [f"{k} {vv:,}" for k, vv in d["confused_with"].items() if k != t][:2]
        tail = ("   mostly called " + ", ".join(wrong)) if wrong else ""
        print(f"  {t:<14} {d['accuracy']:>6.1%}  ({d['correct']:,}/{d['n']:,}){tail}")

    out = dict(n_readings=n, overall_accuracy=round(correct / n, 4),
               off_menu_share=round(off_menu / n, 4), per_class=per_class)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
