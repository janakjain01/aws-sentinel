#!/bin/bash
set -e
cd /root/aws_sentinel
echo "=== 1/5 dataset ==="      && python3 scripts/build_dataset.py
echo "=== 2/5 pipeline ==="     && python3 scripts/run_pipeline.py
echo "=== 3/5 final eval ==="   && python3 scripts/final_eval.py
echo "=== 4/5 live setup ==="   && python3 scripts/setup_live.py
echo "=== 5/5 first screen ===" && python3 scripts/replay.py --once
echo "=== ALL DONE ==="
