# AWS Sentinel

Automated health monitoring for India's automatic weather station network.

**SIH26073** — AI/ML-Based Intelligent Anomaly Detection for Automatic Weather Stations
· Theme: Disaster Management · Category: Software · Team: Code Maniacs

> **AWS here means Automatic Weather Station.** Not Amazon Web Services. This project
> uses no cloud service of any kind — it runs on a laptop.

---

## Quick start

Nothing is pre-built. The database is generated on your machine, because it is ~600 MB.

```bash
pip install -r requirements.txt

python scripts/run_all.py --quick     # 52 stations, 6 months   (~3 minutes)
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

**No server, no Python, no internet?** There is a single-file build of the dashboard:

```bash
python scripts/export_demo.py         # writes ui/aws_sentinel_demo.html
```

Every API response is snapshotted into the page and `fetch()` is swapped for a dictionary
lookup — the rendering code is the same file that runs live, only the transport changes.
Double-click it and all 156 stations are still clickable.

**Windows note.** `make` is not available by default — use the `python` commands above,
which do the same thing. Everything else works unchanged.

**Minimal dependencies.** `python src/serve.py` uses only the standard library. You still
need numpy / pandas / scikit-learn to *build* the data, but not to serve it.

---

## The problem

Thousands of automatic weather stations report unattended across India. When a sensor
fails it does not stop — it keeps transmitting wrong readings, and those readings flow
straight into forecasts, agro-meteorological advisories, crop-insurance settlements and
heatwave warnings until somebody happens to notice.

In May 2024 a Delhi station reported 52.9 °C, which would have been an all-time Indian
record. It reached national news before IMD traced it to a malfunctioning sensor.

## What this does

Screens every incoming reading and returns a verdict — plus, whenever it flags something,
a reason a technician can act on:

```
Amritsar             temp_c differs from neighbouring stations by +5.9
Ludhiana AWS-3       pressure_hpa frozen at 975.2 for 6+ hours - sensor stuck
Bikaner              Dew point above air temperature - physically impossible
Lucknow AWS-3        No data received from station
```

**Only three parameters are screened** — temperature, atmospheric pressure and relative
humidity — because SIH26073 states *"using only the following parameters"*. Dew point is
*derived* from temperature and humidity, not taken as a fourth input. Other columns
(wind, rainfall, battery) exist in the schema because a realistic station record has them,
and because rainfall is what makes generated temperature and humidity move together
correctly — but nothing is ever flagged on them.

---

## How it works

Three independent tests run on the same reading, because each catches what the others
structurally cannot. A trained model then scores severity on top.

| | Layer | Catches |
|---|---|---|
| **1** | **Physical law.** Dew point ≤ air temperature, pressure consistent with elevation, values inside instrument range, no frozen plateaus. | Impossible values, broken relationships, stuck sensors, dead stations |
| **2** | **The station's own history.** Robust median and MAD for *that station, that month, that hour*, held in a baseline table. | Extreme departures from local normal |
| **3** | **Its neighbours.** Five nearest stations, elevation-corrected at 0.0065 °C/m; deviation normalised by the station's own variability, then a 3-day mean tested against a 30-day baseline. | Calibration drift, spikes |
| **4** | **Severity model.** Histogram gradient boosting over 19 residual features. Returns a confidence score from 0 to 1. | Ranking, and subtle cases the rules score weakly |

Two design decisions do most of the work.

**Robust statistics everywhere.** Baselines are computed from the same archive being
screened, so mean and standard deviation would be poisoned by the very faults we are
hunting. Median and MAD are not.

**The rules explain, the model ranks.** The model has no feature for "is the dew point
above the air temperature", so it is structurally blind to physical impossibility — the
rules catch those at 100% and the model at 0%. The rules in turn are crude about drift,
where the model is more precise. Neither layer is redundant, and the numbers below say so
rather than this README asserting it.

**CUSUM was tried first for drift, and failed.** It accumulates a station's seasonal offset
from its neighbours until it alarms on perfectly healthy data. The 3-day-vs-30-day shift
replaced it because the seasonal term appears in both windows and cancels.

### The six failure modes

Following the WMO / MADIS categories for automatic station QC, not invented here.

| Type | Signature |
|---|---|
| `STUCK` | sensor freezes, repeats one value |
| `SPIKE` | isolated implausible jump |
| `DRIFT` | slow calibration loss over days or weeks |
| `DEAD` | no data at all — comms or power |
| `INCONSISTENT` | values individually plausible, physics between them broken |
| `NOISE` | variance explosion — loose wiring, EMI |

---

## Explainability

The problem statement asks for explainable reasoning and names SHAP or LIME as preferable.
Every flagged reading carries three things:

- **A plain-English reason**, generated from whichever rule fired — never hand-written.
- **A confidence score** between 0 and 1, which is what orders the alert queue.
- **Feature attribution** for readings the model flagged on its own: replace one feature
  with its population median, re-score, and the drop in fault probability is that
  feature's contribution. Model-agnostic, and needs nothing beyond the fitted estimator.

`model.attribute()` calls SHAP first and falls back to occlusion when the package is
absent, so `pip install shap` upgrades the explanation with no other change. Both return
values in the same units and the dashboard renders either unchanged. `GET /api/health`
reports which one is live, and the dashboard prints it next to the clock — so the page
never implies SHAP when it is running the fallback.

---

## What it does about a fault

Detection alone leaves the bad reading in the feed. The response layer, in increasing
order of how much it claims:

| Verdict | Action taken | Share of feed |
|---|---|---|
| `pass` | served unchanged | 95.8% |
| `flagged-kept` | served, labelled suspect, downstream decides | 2.9% |
| `withheld` | quarantined — confident it is wrong, will not guess a replacement | 1.2% |
| `repaired` | drift bias removed, or a missing reading reconstructed | 0.1% |

Every flagged reading also carries a **root-cause class** and the **action it implies**.
The class is not a model guess — it comes from which rule fired, in a fixed priority order,
so it is always traceable to a named test:

| Class | Recommended action |
|---|---|
| `DEAD` | Check power supply and communications link |
| `INCONSISTENT` | Cross-check humidity and temperature probes together |
| `STUCK` | Replace or reseat the frozen sensor |
| `SPIKE` | Inspect wiring and connector for intermittent contact |
| `NOISE` | Inspect wiring, shielding and grounding |
| `DRIFT` | Recalibrate against a reference instrument |
| `OUT_OF_RANGE` | Sensor reading outside instrument limits — replace |

A reading flagged by the model alone, with no rule behind it, is labelled `STATISTICAL`
rather than given a cause we cannot justify.

**Reconstruction of a reading that is present is deliberately switched off.** We built it
and measured it making the feed worse: repairing every flagged reading took temperature
from 0.07 °C off to 0.63 °C off, because with stations 40–130 km apart a neighbour-derived
estimate carries ~1.2 °C of its own error — larger than the fault it was correcting. It
runs only where a reading is missing entirely and there is nothing to preserve.

### Predicted maintenance

`diagnose.degradation()` fits a trend to how fast a station is pulling away from its
neighbours over the trailing 30 days and projects when that crosses tolerance, returning
days-to-attention and a severity band. Reported only where the slope is positive,
significant, and lands inside a 90-day horizon — so the list is short by design.

This is a projection from our own data. It has **not** been validated against real sensor
failures, because that needs maintenance records nobody has given us.

---

## Real time, one reading at a time

The batch engine screens a 45-day window and re-derives every rolling statistic from
scratch. That is right for a nightly quality-control pass and wrong for a live network:
the cost of a verdict must not grow with the length of the archive.

`src/stream.py` keeps the state the rules actually need — a short deque per station and
parameter, a few running summaries — and updates it in place. `scripts/bench_stream.py`
screens the same readings both ways and counts the firings per rule family:

| Rule family | Stream | Batch | Agreed |
|---|---|---|---|
| `RANGE` `PHYSICS` `DEAD` `STUCK` `STEP` `CLIMO` | identical | identical | every firing |
| `NOISE` | 70 | 66 | 66 |
| `BUDDY` | 2 | 17 | 1 |
| `DRIFT` | 380 | 95 | 84 |

The first row is the point: every test that needs no history beyond what the streaming
state holds gives the same answer, reading for reading. The last two are the cost of
being causal — the batch path centres a station's neighbour deviation on the median of
the *whole* window, including hours that have not happened yet, and a live system cannot.
Drift is therefore noisier live than in the nightly pass, and the published accuracy is
measured on the nightly pass.

Measured on 28,020 readings from 20 stations, one CPU core:

| | Per reading | Per second |
|---|---|---|
| One at a time | 6.13 ms median, 7.42 ms p95 | 163 |
| Micro-batched by arrival group | 2.56 ms | 391 |

Micro-batching is not a wrapper. The rule layer is genuinely sequential; the model call is
not, and scikit-learn's per-call overhead dominates it — one row costs 2.93 ms, sixty-four
rows cost 3.03 ms in total. Since every station transmits inside the same few minutes,
`push_many()` scores an arrival group together and produces bit-identical verdicts.

## New stations

Three of the nine rule families compare a reading with that station's own past. Run them
on a station commissioned last Tuesday and the baseline is a handful of points — and the
answer looks exactly as confident as one backed by two years of record.

`src/coldstart.py` reports a test only when the history it needs exists, reading the
requirement off the detector's own constants:

| Family | Needs | Why |
|---|---|---|
| `RANGE` `PHYSICS` `DEAD` | none | a fixed limit, an identity, a gap |
| `STUCK` | 6 h | the plateau window |
| `STEP` | 24 h | 1 h for the difference, a day for its scale |
| `BUDDY` | 72 h | enough to estimate the standing offset |
| `NOISE` | 168 h | a 12 h window against a fortnight of scatter |
| `CLIMO` | 336 h | the month-hour bucket needs repeats |
| `DRIFT` | 720 h | the trailing baseline, by definition |

Until all of them are live the verdict is marked `provisional` with the withheld families
named. A new station is never unmonitored — it is monitored with fewer tests, and says so.
`GET /api/readiness` reports it per station.

## Operator feedback

Visible on the dashboard: open a flagged station and answer *was this real?* The
answer changes that station's threshold in front of you, and the panel below shows what
moved. `src/feedback.py`. A field engineer who visits a station and finds the sensor healthy has
learned something the model cannot. Without a way to record it, the same false alarm is
raised every day until the operator stops reading the alerts.

What it does:

1. Stores every confirmation and rejection as a durable label keyed to the exact reading.
2. Adapts the **decision threshold** per station from those labels — a Beta-Binomial
   posterior on "what share of this station's flags are real", bounded to [0.20, 0.80] so
   feedback can tune the system but never switch it off.
3. Mutes a specific rule at a specific station after five rejections with no confirmation.
   Muting is recorded, reversible, and visible in `GET /api/feedback`.

**What it does not do: retrain the model.** The stored labels are the training set a
future retrain would use (`export_training_labels()`), and running that retrain is a
decision a person makes and can roll back, not a nightly side effect. Every accuracy
figure in this README is measured with the feedback store empty, exactly as a new
deployment starts.

## Alerts and access control

`src/alerts.py` delivers episodes to a JSON-lines file (always), an HTTP webhook and SMTP
email (when configured) — standard library only, no account, no third-party service.
`GET /api/health` reports which channels are actually live, so a demo never implies it
sent something it did not.

The part that matters more than the transport is suppression: one alert per (station, root
cause) per six hours, escalation always allowed through, and a clearing notice when the
condition stops. A stuck sensor produces one alert, not twenty-four a day.

`src/auth.py`: set `SENTINEL_API_KEYS` and every `/api` route requires `X-API-Key`,
compared with `hmac.compare_digest`. With it unset the API is open and `/api/health` says
so plainly.

## Scale

`scripts/scale_test.py` replicates the 156-station build up to N stations — same schema,
same rules, same model — and times both paths. One CPU core:

| Stations | Readings | Batch pass | µs/reading | RSS | Streaming, per reading |
|---|---|---|---|---|---|
| 156 | 52,572 | 3.9 s | 74 | 262 MB | 4.45 ms |
| 500 | 168,500 | 40.8 s | 242 | 385 MB | 3.79 ms |
| 1,000 | 337,000 | 98.9 s | 293 | 556 MB | 3.59 ms |
| 2,000 | 674,000 | 211.9 s | 314 | 837 MB | 3.28 ms |

Read the two ends together. The batch pass grows faster than linearly — the neighbour join
is the term that does it — so a national rollout would shard the nightly pass by region.
The streaming path is flat, because a verdict touches one station's state and its five
neighbours and nothing else, so the live network scales by adding processes.

**The flag rate in that run means nothing** and is labelled as such in the JSON: cloned
stations sit at random positions, so their neighbour relationships are fabricated and the
buddy and drift checks fire on that. Those rows measure time, nothing else.

## Running it on real observations

The synthetic build exists because real archives carry no fault labels. But real
data settles things synthetic data cannot, so the repository now includes an executed
NOAA ISD-Lite validation run.

### Current real-data status

**NOAA real-data screening: done. IMD live-network validation: still pending.**
The repository contains `data/real.db` and `data/real_metrics.json` from a run over
**20 stations and 157,646 hourly observations**. The recorded missing-data share is
**18.38%**. The run exercises the real-data ingestion and screening path and records
rule firings plus neighbour-distance statistics. It does not provide labelled fault
accuracy because the archive has no maintenance/fault labels.

The NOAA run must not be described as validation against IMD's live network.


```bash
# 1. station index (~4 MB) and one year of Indian stations
curl -O https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv
#    then fetch <USAF>-<WBAN>-<year>.gz for the stations you want from
#    https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/<year>/

python scripts/ingest_isd.py --history isd-history.csv --dir isd/2023 --year 2023
python scripts/screen_real.py
```

NOAA's Integrated Surface Database is hourly, free, needs no account, and is *raw
station data* rather than reanalysis — so real sensor faults are actually present.
It writes `data/real.db` and never touches the synthetic build.

The loader also applies the dataset-specific adaptations documented in
`docs/REAL_DATA_VALIDATION.md`: ISD pressure is sea-level pressure, and relative
humidity is recovered from temperature and dew point.

**What real data can and cannot show.** No labels means no recall and no detection
accuracy; quoting one would be dishonest. What it does produce:

| Output | Why it matters |
|---|---|
| Flag rate, split rules vs model | On a mostly-healthy network this is the false-alarm rate |
| Neighbour correlation by distance | The buddy check assumes nearby stations move together — this tests that assumption on real weather |
| Dew point above air temperature | Here both are *measured*, so every violation is a genuine disagreement between two instruments |
| Missing-data share | The one piece of free ground truth: a gap is a gap, so this is a true positive rate for `DEAD` |

Two known adaptations, both printed by the loader: ISD reports **sea-level**
pressure, so the pressure-vs-elevation rule is not meaningful on it; and relative
humidity is recovered from temperature and dew point, the mirror of the synthetic
build where dew point is derived from humidity.

---

## Measuring it honestly

Real archives contain unlabelled faults, so they cannot serve as ground truth. Instead we
generate a physically consistent clean series, inject faults of **known type, time and
magnitude**, and score against that record. Dew point is always derived from temperature
and humidity, and station pressure from elevation, so the clean baseline satisfies every
constraint the rule engine tests — by construction.

The SIH26073 evaluation criteria state that submissions are assessed on anomaly-injected
data. That is exactly this method.

The train/test split is by **station**, never by row: training and testing on different
hours of the same station would leak that station's fault signature into the test set.

### Results

156 stations · 1,366,560 readings · 714 injected faults · 208 events inside the scored
window · 109 training stations / 47 held out.

| Fault events caught | |
|---|---|
| Rules only | **89.9%** |
| Model only | **80.3%** |
| Both together | **96.2%** |

| By fault type (hybrid) | |
|---|---|
| `DEAD` / `INCONSISTENT` / `STUCK` / `NOISE` | 100% |
| `SPIKE` | 97.4% |
| `DRIFT` | **75.0%** — the weakest case |

| Per reading | Precision | Recall |
|---|---|---|
| Rules | 0.65 | 0.58 |
| Model | 0.86 | 0.45 |
| Hybrid | 0.64 | 0.64 |

False alarms per 1,000 readings: **2.4** at the model's operating point, 10.1 for the rule
layer alone, 11.6 for the union. Throughput: **168,480 readings in 41 s** on one CPU core,
no GPU at any stage.

**Root-cause labelling**, scored separately by `scripts/eval_root_cause.py` over the
3,429 flagged readings that fall inside a known fault window:

| Injected type | Named correctly |
|---|---|
| `DEAD` / `INCONSISTENT` | 100% |
| `STUCK` | 97.6% |
| `NOISE` | 27.1% |
| `DRIFT` | 10.2% |
| **Overall** | **72.1%** |

The split is the point: a cause derived from a deterministic test is reliable, and a
reading the model flags with no rule behind it gets no cause at all. Detection and
diagnosis are different problems and are reported as such.

Every number above comes from the held-out stations and is reproduced by
`scripts/final_eval.py` and `scripts/eval_root_cause.py`.

---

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

`make serve` runs a dependency-free server (`src/serve.py`) that speaks the same API as the
FastAPI app — useful when you are five minutes from a demo on someone else's laptop. For
the real service:

```bash
uvicorn api:app --app-dir src --port 8000     # /docs gives the OpenAPI UI
```

## API

| Endpoint | Returns |
|---|---|
| `GET /api/status` | Clock position, station counts by state, volume received |
| `GET /api/stations` | Every station with its current verdict and reason |
| `GET /api/episodes?limit=60` | Fault episodes, worst first, with root cause and action |
| `GET /api/station/{id}?hours=336` | Recent readings with the verdict on each |
| `GET /api/neighbours/{id}` | One station against its five nearest, elevation-corrected |
| `GET /api/causes` | Root-cause breakdown across everything currently flagged |
| `GET /api/maintenance` | Sensors predicted to need attention, soonest first |
| `GET /api/feed?hours=3` | The quality-controlled stream: withheld, corrected, passed |
| `GET /api/missed` | Injected faults inside the window that were never flagged |
| `GET /api/curve` | Precision and recall as a function of the model threshold |
| `GET /api/metrics` | Detection accuracy on held-out stations |
| `GET /api/health` | Liveness, whether auth is on, which alert channels are live |
| `GET /api/readiness` | Per station: history depth, and which checks that unlocks |
| `POST /api/feedback` | A field engineer's verdict on one flagged reading |
| `GET /api/feedback` | What that feedback changed: thresholds moved, rules muted |
| `POST /api/alerts/dispatch` | Push current episodes to the configured channels |
| `GET /api/alerts` | Alerts already delivered, newest first |

## Layout

```
src/
  physics.py     meteorological relationships — used to GENERATE and to CHECK
  synth.py       physically consistent synthetic network (spatially correlated weather)
  stations.py    the station list: coordinates, elevation, climate zone
  faults.py      fault injection: the ground-truth engine
  baselines.py   climatological baselines, built once and stored
  detect.py      the three test layers and the plain-English reason codes
  model.py       train / persist / load the severity model, plus attribution
  diagnose.py    root-cause classification and degradation forecasting
  coldstart.py   which tests a station has earned enough history to be judged on
  stream.py      per-reading screening: the live path, with micro-batched scoring
  feedback.py    operator confirmations and rejections, and what they change
  alerts.py      alert routing and suppression: file, webhook, SMTP
  auth.py        API key checking
  repair.py      the response layer: quarantine, bias-correct, reconstruct
  engine.py      screen a trailing window, produce verdicts, run the response
  db.py          schema and connections
  queries.py     all data access, shared by both servers
  api.py         FastAPI service
  serve.py       same API, standard library only
scripts/
  build_dataset.py   generate the network and a year of readings
  run_pipeline.py    inject, detect, score
  final_eval.py      rules vs model vs both, on held-out stations
  eval_root_cause.py did we name the fault correctly, not just catch it
  ingest_isd.py      load real NOAA ISD-Lite observations into data/real.db
  screen_real.py     screen the real archive and report what it can support
  setup_live.py      baselines, model, clock
  replay.py          the live worker
  bench_stream.py    stream vs batch: do they agree, and how fast is one reading
  scale_test.py      time both paths at 156 / 500 / 1,000 / 2,000 stations
  export_demo.py     freeze the whole dashboard into one offline HTML file
  run_all.py         all of the above, in order, one command
  integration_alert_test.py  local HTTP + SMTP integration tests
docs/
  USE_CASES.md             six actors, ten use cases, traceability
  PS_COMPLIANCE.md         every problem-statement requirement, mapped to a file
  EDGE_SPLIT.md            which checks could run on an ESP32, and which cannot
  REAL_DATA_VALIDATION.md  NOAA real-data run, interpretation and remaining validation
  INTEGRATION_TESTS.md     reproducible alert transport tests
  DEPLOYMENT_GAPS.md       implementation vs external/hardware validation status
deploy/
  nginx.aws-sentinel.conf  TLS-termination deployment template
ui/
  live.html                operator dashboard (talks to the API)
  aws_sentinel_demo.html   generated: the offline single-file build
```

## Known limitations

Stated here rather than left for a reviewer to discover.

- **The primary evaluation dataset is simulated, while real-data screening is now also
  demonstrated.** The repository has been run on NOAA ISD-Lite observations for 20 stations
  and 157,646 rows. This is real-data pipeline validation, not IMD-network validation.
- **The live path and the nightly pass do not agree everywhere.** Every test that needs no
  history — range, dew point, stuck, step, gap, climatology — is identical between them,
  reading for reading. The two neighbour-history rules are not: `src/stream.py` cannot
  look ahead, so its scale estimates are thinner early in a station's record and `DRIFT`
  fires roughly four times as often live as in the nightly pass. The published accuracy is
  measured on the nightly pass. `scripts/bench_stream.py` prints the gap.
- **Root-cause accuracy is 72.1%, and unevenly so — and it went DOWN when detection went up.**
  The drift rule that raised event detection to 75% and halved false alarms fires in
  tighter bursts, so fewer individual drift hours carry a `DRIFT` label: naming drift fell
  from 23.6% to 10.2% and noise from 39.8% to 27.1%. We kept the change because catching
  the episode and halving the operator's false alarms matters more than labelling every
  hour of it, but the cost is real and is stated rather than netted out. 96.2% is about
  *catching* faults;
  naming them is a separate question, scored by `scripts/eval_root_cause.py` against the
  type actually injected. Causes that come from a deterministic test are near perfect
  (`DEAD` and `INCONSISTENT` 100%, `STUCK` 98%); `DRIFT` and `NOISE` are weak, because
  those are often flagged by the model with no rule behind them and are labelled
  `STATISTICAL` rather than given an invented cause. 18.6% of labels are `STATISTICAL`
  or `OUT_OF_RANGE` — neither of which is an injected fault type.
- **Drift is the weakest case.** Detected at the episode level but late; the first days of
  a slow ramp are genuinely indistinguishable from weather. The drift test also needs 30
  days of history before it can fire, so a newly installed station cannot be assessed for
  a month.
- **The buddy check needs density.** Neighbours must be close enough to share weather. On a
  sparse sub-network the spatial test degrades, and a correlated regional failure — a shared
  power or comms outage — would defeat it. Physics and climatology still hold. Untested,
  and a limitation MADIS and TITAN share.
- **The feedback loop does not retrain.** It adapts a per-station threshold and can mute a
  rule; the field reports are stored as labels, but no model is refitted from them.
- **Predicted maintenance is unvalidated.** It is a projection from our own data, never
  checked against real sensor-failure records, because nobody has given us maintenance logs.
- **The scale test uses cloned stations.** It measures time honestly; the flag rate in that
  run is an artefact of placing clones at random positions and is labelled as such.
- **SMTP and webhook delivery are implemented and locally integration-tested, but not yet
  validated against a production endpoint.** `scripts/integration_alert_test.py` exercises
  real local HTTP and SMTP protocol exchanges, including cooldown suppression.
  `GET /api/health` still reports which configured channels are live rather than asserting
  that an external service accepted an alert.
- **TLS termination is deployment configuration, not application code.**
  `deploy/nginx.aws-sentinel.conf` provides a reverse-proxy template, but production
  certificate paths, hostname and network policy must be supplied by the deployment.
- **SMS delivery is not implemented.** No provider was specified, so no provider-specific
  dependency or credentials are invented here.
- **ESP32 edge deployment remains design-only.** `docs/EDGE_SPLIT.md` documents the split,
  but hardware has not been flashed or measured.
- **IMD live-network testing remains pending.** The current real-data evidence is NOAA ISD-Lite.

## Prior art

Not the first system to do this, and the deck says so. NOAA runs
[MADIS](https://madis.ncep.noaa.gov/madis_qc.shtml) and MET Norway runs
[TITAN / titanlib](https://github.com/metno/titanlib) for automated observation QC; WMO
publishes guidelines for AWS quality control. Those are rule engines, US- and Nordic-tuned,
and they flag rather than diagnose. What is missing is an Indian, learning, explainable
version that names the failing sensor and what to do about it — which is what this is.
