"""Build everything, on any operating system, with one command.

    python scripts/run_all.py            full build  (~12 minutes)
    python scripts/run_all.py --quick    52 stations, 6 months  (~3 minutes)

Then:
    python src/serve.py                  the dashboard, on http://127.0.0.1:8000
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run(label, args):
    print(f"\n{'='*64}\n  {label}\n{'='*64}", flush=True)
    t = time.time()
    r = subprocess.run([PY] + args, cwd=ROOT)
    if r.returncode != 0:
        print(f"\nFAILED at: {label}", file=sys.stderr)
        sys.exit(r.returncode)
    print(f"  -- {label} finished in {time.time()-t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smaller network and shorter history, for a fast first run")
    a = ap.parse_args()
    q = ["--quick"] if a.quick else []

    t0 = time.time()
    run("1/5  Generate the station network and its readings", ["scripts/build_dataset.py"] + q)
    run("2/5  Inject faults, run detection, score it",        ["scripts/run_pipeline.py"])
    run("3/5  Rules vs model vs both, on held-out stations",  ["scripts/final_eval.py"])
    run("4/5  Baselines, severity model, clock",              ["scripts/setup_live.py"])
    run("5/5  First screening pass",                          ["scripts/replay.py", "--once"])

    print(f"\n{'='*64}")
    print(f"  Ready in {time.time()-t0:.0f}s.")
    print("  Start the service:   python src/serve.py")
    print("  Then open:           http://127.0.0.1:8000")
    print("  Optional, another terminal, to watch the clock advance:")
    print("                       python scripts/replay.py --speed 6 --tick 5")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
