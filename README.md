# AWS Sentinel

Automated health monitoring for India's automatic weather station network.

**SIH26073** — AI/ML-Based Intelligent Anomaly Detection for Automatic Weather Stations
· Theme: Disaster Management · Category: Software

---

## Quick start

Nothing is pre-built — the database is generated on your machine, because it is 300 MB.

```bash
pip install -r requirements.txt

python scripts/run_all.py --quick     # 52 stations, 6 months   (~90 seconds)
python src/serve.py                   # then open http://127.0.0.1:8000
```

That is the whole demo. `--quick` exists so you are not waiting on a full build while
iterating; drop it for the real thing:

```bash
python scripts/run_all.py             # 156 stations, one year  (~12 minutes)
```

To watch the clock advance and stations change state live, leave the server running and
open a second terminal:

```bash
python scripts/replay.py --speed 6 --tick 5
```

**Windows note.** `make` is not available by default — use the `python` commands above,
which do the same thing. Everything else works unchanged.

**No dependencies at all?** `python src/serve.py` uses only the standard library. You
still need numpy / pandas / scikit-learn to *build* the data, but not to serve it.

---
## The problem

Thousands of automatic weather stations report unattended across India. When a sensor
fails it does not stop — it keeps transmitting wrong readings, and those readings flow
straight into forecasts, agro-meteorological advisories, crop-insurance settlements and
heatwave warnings until somebody happens to notice.

In May 2024 a Delhi station reported 52.9 °C, which would have been an all-time Indian
record. It reached national news before IMD traced it to a malfunctioning sensor; the
true value was about three degrees lower.

## What this does

Screens every incoming reading and returns a verdict: **pass, suspect, or fail** — and,
whenever it flags something, a reason a technician can act on:

```
Amritsar             rh_pct frozen at 42.8 for 6+ hours - sensor stuck
Lucknow AWS-3        No data received from station
Sohra (Cherrapunji)  Dew point above air temperature - physically impossible
Bhopal               temp_c has drifted -3.7 from neighbours and stayed there - calibration loss
```

## How it works

Three independent tests run on the same reading, because each catches what the others
structurally cannot.

| | Test | Catches |
|---|---|---|
| **1** | **Physical law.** Dew point ≤ air temperature, rain implies humid air, pressure consistent with elevation, values inside instrument range, no frozen plateaus. | Impossible values, broken relationships, stuck sensors, dead stations |
| **2** | **The station's own history.** Robust median and MAD for *that station, that month, that hour*, held in a baseline table. | Extreme departures from local normal |
| **3** | **Its neighbours.** The five nearest stations, elevation-corrected; deviation normalised by the station's own variability, then a 3-day mean tested against a 30-day baseline. | Calibration drift, spikes |
| **4** | **Severity model.** Histogram gradient boosting over 21 residual features, ranking what the operator reads first. | Ranking, and subtle cases the rules score weakly |

Two design decisions do most of the work:

**Robust statistics everywhere.** Baselines are computed from the same archive being
screened, so mean and standard deviation would be poisoned by the very faults we are
hunting. Median and MAD are not.

**The rules explain, the model ranks.** The model has no feature for "is the dew point
above the air temperature", so it is structurally blind to physical impossibility — the
rules catch those at 100%. The rules in turn are crude about drift, where the model is
far more precise. Neither is redundant.

## Measuring it honestly

Real archives contain unlabelled faults, so they cannot serve as ground truth. Instead
we generate a physically consistent clean series, inject faults of **known type, time and
magnitude**, and score against that. Dew point is always *derived* from temperature and
humidity, and station pressure from elevation, so the clean baseline satisfies every
constraint the rule engine tests — by construction.

The train/test split is by **station**, never by row: training and testing on different
hours of the same station would leak that station's fault signature into the test set.

Every number reported by the service comes from the held-out stations.

## Running it

```bash
pip install -r requirements.txt
make demo          # build data, inject faults, train, prepare the live tables (~12 min)
make serve         # http://127.0.0.1:8000
make replay        # second terminal: advance the clock and re-screen
```

Or with Docker:

```bash
docker compose up --build
```

`make serve` runs a dependency-free server (`src/serve.py`) that speaks the same API as
the FastAPI app — useful when you are five minutes from a demo on someone else's laptop.
For the real service:

```bash
uvicorn api:app --app-dir src --port 8000     # /docs gives the OpenAPI UI
```

## API

| Endpoint | Returns |
|---|---|
| `GET /api/status` | Clock position, station counts by state, volume received |
| `GET /api/stations` | Every station with its current verdict and reason |
| `GET /api/episodes?limit=60` | Fault episodes, worst first |
| `GET /api/station/{id}?hours=336` | Recent readings with the verdict on each |
| `GET /api/metrics` | Detection accuracy on held-out stations |

## Layout

```
src/
  physics.py     meteorological relationships — used to GENERATE and to CHECK
  synth.py       physically consistent synthetic network (spatially correlated weather)
  faults.py      fault injection: the ground-truth engine
  baselines.py   climatological baselines, built once and stored
  detect.py      the three test layers and the plain-English reason codes
  model.py       train / persist / load the severity model
  engine.py      screen a trailing window, produce verdicts
  queries.py     all data access, shared by both servers
  api.py         FastAPI service
  serve.py       same API, standard library only
scripts/
  build_dataset.py   generate the network and a year of readings
  run_pipeline.py    inject, detect, score
  final_eval.py      rules vs model vs both, on held-out stations
  setup_live.py      baselines, model, clock
  replay.py          the live worker
ui/
  live.html          operator dashboard (talks to the API)
```

## Known limitations

- **The station data is simulated.** The pipeline reads the same schema either way, so
  swapping in a real feed is a configuration change — but nothing here has yet been run
  against IMD's network.
- **Drift is the weakest case.** It is detected at the episode level but late; the first
  days of a slow ramp are genuinely indistinguishable from weather.
- **The buddy check needs density.** Neighbours must be close enough to share weather.
  On a sparse sub-network the spatial test degrades toward useless, and the service
  should fall back to the first two layers there.

## Prior art

Not the first system to do this, and the deck says so. NOAA runs
[MADIS](https://madis.ncep.noaa.gov/madis_qc.shtml) and MET Norway runs
[TITAN / titanlib](https://github.com/metno/titanlib) for automated observation QC; WMO
publishes guidelines for AWS quality control. Those are rule engines, US- and
Nordic-tuned, without an operator interface. What is missing is an Indian, learning,
explainable version — which is what this is.
