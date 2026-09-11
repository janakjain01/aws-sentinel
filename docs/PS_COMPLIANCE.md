# SIH26073 — compliance map

Every requirement in the problem statement, the file that implements it, and the evidence.
Nothing is marked done on the strength of an intention.

Legend: **Done** · **Partial** (built, with a stated limit) · **Not built**

---

## Problem statement

> Develop an AI/ML-based intelligent anomaly detection system capable of automatically
> identifying abnormal, inconsistent, or faulty observations from Automatic Weather
> Stations **in real time** using **only** Temperature (°C), Atmospheric Pressure (hPa),
> Relative Humidity (%).

| Constraint | Where it is enforced | Status |
|---|---|---|
| Only three parameters | `PARAMS` in `src/detect.py`, `src/baselines.py`, `src/repair.py` | **Done** — dew point is *derived* from the two, never taken as a fourth input |
| Real time | `src/stream.py`, `scripts/bench_stream.py` | **Done** — 6.127 ms per reading, 390/s micro-batched, one core |
| Distinguish weather from sensor fault | neighbour comparison in `src/detect.py` | **Done** — a heatwave lifts the region; a fault disagrees with all five neighbours |
| Minimise false alarms | measured, `scripts/final_eval.py` | **Done** — 2.4/1,000 at the model's operating point, 11.6/1,000 for the full system |
| Scalable across large networks | `scripts/scale_test.py` | **Done to 2,000 stations** — streaming cost flat, batch pass grows faster than linearly |

## Objectives

| # | Objective | Implementation | Evidence | Status |
|---|---|---|---|---|
| 1 | Detect anomalies in real-time streams | `src/stream.py` | `data/stream_metrics.json` | **Done** |
| 2 | Sensor faults, spikes, frozen values, comms errors | `src/detect.py` R1–R9 | per-type table below | **Done** |
| 3 | Learn normal temporal and seasonal patterns | `src/baselines.py` | 134,784 (station, param, month, hour) buckets | **Done** |
| 4 | Multivariate consistency analysis | `src/physics.py` + `PHYSICS_dewpoint` | dew point ≤ air temperature, pressure vs elevation | **Done** |
| 5 | Confidence scores and explainable reasoning | `src/model.py` `attribute()`, `detect.describe()` | every flag carries a score and a sentence | **Done** — SHAP is a one-line install away via `try_shap()`, not currently installed |
| 6 | Predict sensor degradation and maintenance | `src/diagnose.py` `degradation()` | `GET /api/maintenance` | **Partial** — never validated against real failure records; nobody has given us maintenance logs |
| 7 | Suggest corrected/imputed values *(optional)* | `src/repair.py` | feed shares in the README | **Done** — reconstruction of a *present* reading is deliberately off, and the measurement behind that decision is published |

## Expected outputs

| Output | Where | Status |
|---|---|---|
| Real-time anomaly alerts | `src/alerts.py`, `POST /api/alerts/dispatch` | **Done** — file sink always; webhook and SMTP when configured; six-hour suppression per station and cause |
| Severity and confidence scores | `score` on every verdict, severity per episode | **Done** |
| Root-cause classification | `src/diagnose.py` `classify()` | **Done** — 72.1% correct, measured, per-type figures published |
| Visualization dashboard | `ui/live.html`, `ui/aws_sentinel_demo.html` | **Done** — and a single-file offline build |
| Sensor health status | `station_status`, `GET /api/stations`, `GET /api/readiness` | **Done** |
| Corrected data estimation *(optional)* | `src/repair.py`, `GET /api/feed` | **Done** |

## Suggested technologies

| | Status |
|---|---|
| Explainable AI (SHAP/LIME) *(Preferable)* | **Done, backend depends on the environment** — `model.attribute()` calls SHAP first and falls back to occlusion attribution when the package is absent. `pip install shap` is the only change needed. `GET /api/health` reports which one is live and the dashboard prints it, so the page never implies SHAP when it is running the fallback. |
| Edge AI on ESP32 | **Not built** — no hardware, and an untested claim is worse than none. `docs/EDGE_SPLIT.md` sets out which five of the nine checks could run on the chip and which three structurally cannot. |

## Evaluation criteria

| Criteria | Weight | What we can show |
|---|---|---|
| Innovation & Novelty | 25% | An operator feedback loop that retunes a station's threshold and can mute a rule there; a cold-start gate so a new station is never judged on history it does not have; root cause measured, not asserted; three approaches tried and rejected *with the numbers that killed them* |
| Detection Accuracy | 20% | **96.2%** of fault events on 47 stations held out of training, 208 events |
| Real-Time Capability | 15% | Per-reading path, measured; agrees exactly with the batch path on every history-free rule |
| Explainability | 10% | Plain-English reason from the rule that fired, plus per-feature attribution on model-only flags |
| Scalability | 10% | 2,000 stations timed; streaming 3.277 ms per reading vs 4.454 ms at 156 |
| Practical Deployability | 10% | SQLite + Docker, API keys, alert routing, no GPU, no cloud service, runs on a laptop |
| Visualization/UI | 5% | Live dashboard and an offline single-file build with all 156 stations clickable |
| Energy Efficiency | 5% | 168,480 readings in 41 s on one CPU core, zero GPU at any stage |

## Detection, by fault type

Held-out stations, anomaly-injected data — the method the criteria specify.

| Fault type | Events caught |
|---|---|
| No data (`DEAD`) | 100% |
| Physically inconsistent | 100% |
| Stuck / flatline | 100% |
| Noise burst | 100% |
| Spike | 97.4% |
| Calibration drift | 75.0% — the weakest case |
| **All events** | **96.2%** |

Rules alone 89.9%, model alone 80.3%. Neither layer is redundant, and the gap is why both run.

## The statement's own example case

> An AWS suddenly reports a temperature of 55 °C with extremely high humidity and abnormal
> pressure variation while neighboring stations show normal conditions.

Run through the system:

```
reported     temp 55.0 C   humidity 96 %   pressure 968.0 hPa
neighbours   temp 22.2 C   humidity 56 %   pressure 985.0 hPa

status       fault
confidence   0.998
reason       temp_c jumped more than 8 in one hour - implausible step
root cause   DRIFT                       <- WRONG. It should read SPIKE.
action       Recalibrate against a reference instrument
rules fired  STEP_temp_c, STEP_pressure_hpa, BUDDY_temp_c, BUDDY_pressure_hpa,
             NOISE_pressure_hpa, CLIMO_temp_c, CLIMO_pressure_hpa
```

Detected, scored, spatially and temporally reasoned, alerted. The **root-cause label is
wrong**, and it is left wrong on purpose: the obvious fix was tried and measured, and it
cost three points of overall root-cause accuracy while winning on a class that is 24 of
3,429 scored readings. The experiment and its numbers are recorded in `src/diagnose.py`.

## Output requirement

> Fully executable code with example usage and a document explaining various use cases

| | Where |
|---|---|
| Fully executable code | the repository; `python scripts/run_all.py --quick` builds everything in about three minutes |
| Example usage | `README.md` quick start, `python src/serve.py`, and `ui/aws_sentinel_demo.html` which needs nothing at all |
| Use-case document | `docs/USE_CASES.md` — six actors, ten use cases, traceability |

## Grand challenge

> Can AI build a self-aware and self-healing weather observation network?

**Self-aware — partly, and the part that exists is real.** Every station reports how deep
its record is and which of the nine checks that unlocks (`GET /api/readiness`); a verdict
backed by four days of history is labelled `provisional` rather than presented with the
same confidence as one backed by two years.

**Self-healing — partly, and the limit is stated.** Bad readings are quarantined, drift
bias is corrected, and a field engineer's answer changes what that station raises next
time. What it does **not** do is retrain the model from those reports. The labels are
stored for a retrain; running one is a decision a person makes and can roll back.

---

*Every figure above is reproduced by `scripts/final_eval.py`, `scripts/eval_root_cause.py`,
`scripts/bench_stream.py` and `scripts/scale_test.py`.*
