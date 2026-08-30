.PHONY: help setup data pipeline eval live serve replay demo clean

help:
	@echo "make demo      full build then start the service (about 12 minutes)"
	@echo "make data      generate the station network and a year of readings"
	@echo "make pipeline  inject faults, run detection, score it"
	@echo "make eval      rules vs model vs both, on held-out stations"
	@echo "make live      prepare the live tables, baselines and model"
	@echo "make serve     start the API on :8000"
	@echo "make replay    advance the clock and re-screen continuously"

setup:
	pip install -r requirements.txt

data:
	python scripts/build_dataset.py

pipeline:
	python scripts/run_pipeline.py

eval:
	python scripts/final_eval.py

live:
	python scripts/setup_live.py
	python scripts/replay.py --once

serve:
	python src/serve.py --port 8000

replay:
	python scripts/replay.py --speed 6 --tick 5

demo: data pipeline eval live
	@echo
	@echo "Now run 'make serve' and open http://127.0.0.1:8000"
	@echo "In a second terminal run 'make replay' to watch the clock advance."

clean:
	rm -f data/*.db data/*.pkl data/*.json data/*.log data/*.joblib
