FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY ui/ ui/
RUN mkdir -p data

ENV PYTHONPATH=/app/src
EXPOSE 8000

# Build the dataset on first run, then serve. Skipped if data/ is a mounted
# volume that already holds a database.
CMD ["sh", "-c", "[ -f data/aws.db ] || (python scripts/build_dataset.py && python scripts/run_pipeline.py && python scripts/final_eval.py && python scripts/setup_live.py && python scripts/replay.py --once); uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000"]
