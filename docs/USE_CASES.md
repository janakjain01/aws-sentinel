# AWS Sentinel — Use Case Document

**SIH26073** · AI/ML-Based Intelligent Anomaly Detection for Automatic Weather Stations
Theme: Disaster Management · Category: Software · Team: Code Maniacs

> **AWS here means Automatic Weather Station.** Not Amazon Web Services. Nothing in this
> system runs on a cloud service.

This document describes who uses the system, what they do with it, and — for each use
case — which part of the code actually implements it. Where a use case is only partly
implemented, that is stated in the row rather than left for the reader to discover.

---

## 1. Actors

| Actor | Who they are | What they want |
|---|---|---|
| **AWS Network Operator** | Duty staff at a regional or national AWS control centre | To know, before the data goes out, which stations are lying |
| **Field Maintenance Engineer** | The person who drives to the station | A named fault and a named action, not "anomaly detected" |
| **Forecaster / Data Consumer** | Numerical model, agro-advisory desk, warning cell | A feed where every value is either trustworthy or labelled |
| **Quality Control Officer** | Responsible for the archive and for what was published | An audit trail: what was flagged, why, and what happened next |
| **System Administrator** | Runs the service | Deployment, access control, alert routing |
| **The Station itself** | An AWS transmitting on its own schedule | Nothing — it is the source, included because it is the trigger for every real-time flow |

---

## 2. Use case diagram

```mermaid
graph LR
  STN([AWS Station])
  OP([Network Operator])
  FE([Field Engineer])
  FC([Forecaster / Consumer])
  QC([QC Officer])
  SA([Administrator])

  UC1[UC-1 Screen an incoming reading]
  UC2[UC-2 Review the network state]
  UC3[UC-3 Diagnose root cause]
  UC4[UC-4 Receive an alert]
  UC5[UC-5 Report back from the field]
  UC6[UC-6 Consume the clean feed]
  UC7[UC-7 Plan maintenance]
  UC8[UC-8 Audit a past decision]
  UC9[UC-9 Commission a new station]
  UC10[UC-10 Operate the service]

  STN --> UC1
  UC1 --> UC3
  UC1 --> UC6
  OP --> UC2
  OP --> UC4
  UC2 --> UC3
  FE --> UC4
  FE --> UC5
  FE --> UC7
  UC5 --> UC1
  FC --> UC6
  QC --> UC8
  OP --> UC9
  SA --> UC10
```

The one arrow worth reading twice is `UC-5 → UC-1`: the field engineer's answer comes
back into screening. That is the only loop in the diagram, and it is what turns a
one-way alarm into a system that gets quieter where it was wrong.

---

## 3. Use cases

### UC-1 · Screen an incoming reading

| | |
|---|---|
| **Primary actor** | AWS Station (trigger) |
| **Goal** | Every reading gets a verdict before it is used |
| **Trigger** | A reading arrives |
| **Precondition** | The station is registered with coordinates and elevation |
| **Implemented in** | `src/stream.py` (per reading), `src/engine.py::screen` (batch window) |

**Main flow**

1. The reading arrives with station id, timestamp, temperature, pressure, humidity.
2. Physical-law checks run: range, dew point ≤ air temperature, frozen plateau, gap.
3. The station's own climatology is looked up for that month and hour; a robust
   z-score is computed.
4. The five nearest stations are compared against it, elevation-corrected.
5. The severity model scores the residuals; a threshold decides.
6. A verdict is emitted: status, score, plain-English reason, root cause, action.

**Alternate flows**

- *A1 — the station is new.* Any test needing history it does not have is withheld and
  the verdict is marked `provisional`, naming the withheld families
  (`src/coldstart.py`). The station is still screened on range, physics, stuck and gap.
- *A2 — the parameter is missing.* Absence is itself the `DEAD` signal, not an error.
- *A3 — the operator has muted a rule here.* The rule is skipped for this station and
  the mute is visible in `GET /api/feedback` (`src/feedback.py`).

**Postcondition** A verdict row exists for that reading. Nothing is overwritten.

---

### UC-2 · Review the network state

| | |
|---|---|
| **Primary actor** | Network Operator |
| **Goal** | See at a glance which stations need attention now |
| **Implemented in** | `ui/live.html`, `GET /api/status`, `/api/stations`, `/api/episodes` |

**Main flow** — the operator opens the dashboard, sees every station on the map coloured
by state, sorts the episode list by severity, and clicks a station to see its three
parameters plotted with the flagged hours marked.

**Alternate flow** — *A1:* consecutive flagged readings are collapsed into one episode,
so a stuck sensor is one line, not two hundred (`engine.episodes`).

---

### UC-3 · Diagnose the root cause

| | |
|---|---|
| **Primary actor** | Network Operator, then Field Engineer |
| **Goal** | Turn "this is wrong" into "this is what is wrong and what to do" |
| **Implemented in** | `src/diagnose.py::classify`, `recommended_action` |

**Main flow** — the class comes from which rule fired, in a fixed priority order that
puts causes above the symptoms they produce, so the label is always traceable to a
deterministic test. Each class carries one recommended action.

**Alternate flow** — *A1:* a reading the model flagged with no rule behind it is labelled
`STATISTICAL` and given no cause. The system does not guess.

**Measured, not asserted** — root-cause labelling is correct for 72.1% of the flagged
readings inside a known fault window (`scripts/eval_root_cause.py`). `DEAD` and
`INCONSISTENT` are at 100%, `STUCK` 97.6%, `NOISE` 27.1%, `DRIFT` 10.2%. The weak cases are named
because a reviewer will find them anyway.

---

### UC-4 · Receive an alert

| | |
|---|---|
| **Primary actor** | Network Operator / Field Engineer |
| **Goal** | Learn about a fault without having the dashboard open |
| **Implemented in** | `src/alerts.py`, `POST /api/alerts/dispatch`, `GET /api/alerts` |

**Main flow** — an episode is assigned a severity from its root cause and duration, then
delivered to the configured channels: a JSON-lines file always, an HTTP webhook and SMTP
email when configured.

**Alternate flows**

- *A1 — the same fault is still open.* Suppressed for a six-hour cooldown. A stuck sensor
  produces one alert, not twenty-four a day.
- *A2 — the severity rises.* Escalation always goes through, cooldown or not.
- *A3 — nothing is configured.* Only the file sink runs, and `GET /api/health` reports
  exactly which channels are live. The system never implies it sent something it did not.

---

### UC-5 · Report back from the field

| | |
|---|---|
| **Primary actor** | Field Maintenance Engineer |
| **Goal** | Tell the system it was right, or that it was wrong |
| **Implemented in** | `src/feedback.py`, `POST /api/feedback` |

**Main flow**

1. The engineer visits the station and finds what is actually there.
2. They post `confirmed` or `rejected` against the specific reading, with free text for
   what they found.
3. The report is stored as a durable label.
4. That station's decision threshold is recomputed from a Beta-Binomial posterior over
   its confirmations and rejections, bounded to [0.20, 0.80].
5. A rule rejected five times at that station with no confirmation is muted there.

**What this explicitly does not do** — it does not retrain the model. The stored labels
are the training set a future retrain would use (`export_training_labels`), and running
that retrain is a decision a person makes and can roll back, not a nightly side effect.

---

### UC-6 · Consume the quality-controlled feed

| | |
|---|---|
| **Primary actor** | Forecaster / downstream model |
| **Goal** | Values that are either trustworthy or labelled |
| **Implemented in** | `src/repair.py`, `GET /api/feed` |

**Main flow** — each served value carries how it was produced and how far it can be
trusted: `pass`, `flagged-kept`, `withheld`, `repaired`. Nothing is silently overwritten.

**Business rule that cost us something to learn** — reconstructing a reading that is
*present* is switched off. It was built and measured making the feed worse: repairing
every flagged reading moved temperature from 0.07 °C off to 0.63 °C off, because with
stations 40–130 km apart a neighbour-derived estimate carries about 1.2 °C of its own
error. Reconstruction runs only where a reading is missing entirely.

---

### UC-7 · Plan maintenance before the failure

| | |
|---|---|
| **Primary actor** | Field Maintenance Engineer |
| **Goal** | Visit the station before it starts publishing wrong numbers |
| **Implemented in** | `src/diagnose.py::degradation`, `GET /api/maintenance` |

**Main flow** — a trend is fitted to how fast a station is pulling away from its
neighbours over the trailing 30 days and projected forward to when it crosses tolerance,
returning days-to-attention and a severity band. Reported only where the slope is
positive, significant, and lands inside a 90-day horizon.

**Stated limitation** — this is a projection from our own data. It has *not* been
validated against real sensor-failure records, because that needs maintenance logs we do
not have.

---

### UC-8 · Audit a past decision

| | |
|---|---|
| **Primary actor** | QC Officer |
| **Goal** | Reconstruct why a reading was flagged, months later |
| **Implemented in** | `verdicts`, `episodes`, `feedback`, `alerts` tables; `GET /api/missed`, `/api/curve`, `/api/metrics` |

**Main flow** — every verdict is stored with the rules that fired, the score, the reason
text and the root cause. `GET /api/missed` shows the injected faults inside the window
that were never flagged, which is the honest half of the accuracy story.

---

### UC-9 · Commission a new station

| | |
|---|---|
| **Primary actor** | Network Operator |
| **Goal** | A newly installed station is monitored from day one without being either red or blindly trusted |
| **Implemented in** | `src/coldstart.py` |

**Main flow** — the tests needing no history run immediately. Tests needing history
(`STEP` 24 h, `BUDDY` 72 h, `NOISE` 168 h, `CLIMO` 336 h, `DRIFT` 720 h) switch on as the
record deepens. Until all of them are live the station's verdicts are marked
`provisional`, with the withheld families named, and `station_readiness()` reports how
many days remain.

**Why it matters** — without this, a station commissioned last week is judged against a
"baseline" of a handful of points, and the answer looks exactly as confident as one
backed by two years of record.

---

### UC-10 · Operate the service

| | |
|---|---|
| **Primary actor** | System Administrator |
| **Implemented in** | `src/api.py`, `src/auth.py`, `src/serve.py`, `Dockerfile` |

**Main flow** — set `SENTINEL_API_KEYS` and every `/api` route requires `X-API-Key`,
compared in constant time. With it unset the API is open and `GET /api/health` says so
plainly, because an auth layer that silently does nothing is worse than none at all.
`/api/health` is exempt so a load balancer can probe it.

---

## 4. Traceability — problem statement to code

| Required capability | Where it lives | Status |
|---|---|---|
| Detect anomalies in AWS data | `src/detect.py`, `src/model.py` | Implemented, measured on held-out stations |
| Use only temperature, pressure, relative humidity | `PARAMS` in `detect.py`, `baselines.py`, `repair.py` | Implemented; enforced, dew point is derived not input |
| Classify the type of anomaly | `src/diagnose.py::classify` | Implemented; 72.1% correct, per-type figures published |
| Explainable reasoning | `detect.describe`, `model.attribute`, `model.try_shap` | Implemented; occlusion attribution, SHAP used automatically if installed |
| Real-time detection | `src/stream.py`, `scripts/bench_stream.py` | Implemented; per-reading path with measured latency |
| Corrected / imputed values | `src/repair.py` | Implemented; reconstruction of present readings deliberately disabled and the measurement for that decision published |
| Predict sensor degradation and maintenance need | `src/diagnose.py::degradation` | Implemented; **not** validated against real failure records |
| Alerting to operators | `src/alerts.py` | Implemented; file sink always, webhook and SMTP when configured |
| Operator feedback / self-improvement | `src/feedback.py` | Implemented as threshold adaptation and rule muting. **Not** model retraining |
| Scale to a national network | `scripts/scale_test.py` | Measured to the sizes in `data/scale_metrics.json`; anything beyond that is untested |

---

## 5. Out of scope, stated plainly

These are things a reader might reasonably expect and will not find:

- **No test on labelled real IMD AWS data.** Real archives carry no fault labels. The
  system has been *run* on real NOAA ISD-Lite observations (`scripts/screen_real.py`),
  which settles flag rate and the neighbour assumption, but no accuracy figure can come
  from unlabelled data and none is quoted.
- **No edge deployment.** There is no ESP32 or on-station build. Screening is central.
- **No model retraining from field reports.** See UC-5.
- **No cloud service of any kind.** The whole system runs on one laptop.
