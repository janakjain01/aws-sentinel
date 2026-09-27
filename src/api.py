"""FastAPI service.

    uvicorn api:app --reload --port 8000        (from src/)
    python -m uvicorn src.api:app --port 8000   (from the project root)
"""
import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import alerts as al
import auth
import feedback as fbk
import queries as q

ROOT = os.path.join(os.path.dirname(__file__), "..")
UI = os.path.join(ROOT, "ui", "live.html")

app = FastAPI(title="AWS Sentinel", version="1.0",
              description="Health monitoring for automatic weather stations")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_con = q.connect()
fbk.init(_con)
_router = al.Router(_con)


@app.middleware("http")
async def require_key(request: Request, call_next):
    """Every /api route needs a key when SENTINEL_API_KEYS is set.

    /api/health is exempt so a load balancer can probe the service, and the UI
    itself is exempt because it is a static file, not data.
    """
    path = request.url.path
    if path.startswith("/api") and path != "/api/health":
        if not auth.check(request.headers.get("X-API-Key")):
            return JSONResponse({"detail": "missing or invalid X-API-Key"},
                                status_code=401)
    return await call_next(request)


@app.get("/api/health")
def health():
    """Liveness, and an honest statement of whether the API is protected."""
    import model as _m
    return dict(status="ok", auth=auth.status(), alert_channels=_router.channels(),
                explanation=_m.explanation_backend())


@app.post("/api/feedback")
def post_feedback(body: dict):
    """A field engineer's verdict on one flagged reading.

    Body: station_id, ts, verdict ('confirmed'|'rejected'), and optionally
    root_cause, rules, actual, operator, note.
    """
    try:
        return fbk.record(_con, body["station_id"], body["ts"], body["verdict"],
                          root_cause=body.get("root_cause", ""),
                          rules=body.get("rules", ""), actual=body.get("actual", ""),
                          operator=body.get("operator", ""), note=body.get("note", ""))
    except KeyError as e:
        raise HTTPException(422, f"missing field: {e.args[0]}")
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/api/feedback")
def get_feedback():
    """What the feedback loop has changed: thresholds moved, rules muted."""
    return fbk.summary(_con)


@app.post("/api/alerts/dispatch")
def dispatch(limit: int = 50):
    """Push current fault episodes to the configured channels, rate-limited."""
    return _router.dispatch(q.episodes(_con, limit), limit=limit)


@app.get("/api/alerts")
def alert_log(limit: int = 100):
    """Alerts already delivered, newest first."""
    rows = _con.execute(
        """SELECT station_id, root_cause, severity, reason, action, sent_at,
                  channel, status FROM alerts ORDER BY id DESC LIMIT ?""",
        (limit,)).fetchall()
    cols = ["station_id", "root_cause", "severity", "reason", "action",
            "sent_at", "channel", "status"]
    return [dict(zip(cols, r)) for r in rows]


MAP_UI = os.path.join(ROOT, "ui", "map_dashboard.html")
SIM_UI = os.path.join(ROOT, "ui", "fault_simulator.html")
TREND_UI = os.path.join(ROOT, "ui", "trend_report.html")


@app.get("/", include_in_schema=False)
def index():
    if not os.path.exists(UI):
        return JSONResponse({"service": "AWS Sentinel", "docs": "/docs"})
    return FileResponse(UI)


@app.get("/map", include_in_schema=False)
def map_page():
    if not os.path.exists(MAP_UI):
        raise HTTPException(404, "map dashboard not found")
    return FileResponse(MAP_UI)


@app.get("/simulator", include_in_schema=False)
def sim_page():
    if not os.path.exists(SIM_UI):
        raise HTTPException(404, "fault simulator not found")
    return FileResponse(SIM_UI)


@app.get("/trends", include_in_schema=False)
def trends_page():
    if not os.path.exists(TREND_UI):
        raise HTTPException(404, "trend report not found")
    return FileResponse(TREND_UI)


@app.get("/api/trends", include_in_schema=False)
@app.get("/data/trend_report.json", include_in_schema=False)
def trend_json():
    trend_path = os.path.join(ROOT, "data", "trend_report.json")
    if not os.path.exists(trend_path):
        raise HTTPException(404, "trend data not generated yet")
    return FileResponse(trend_path, media_type="application/json")


@app.get("/api/status")
def status():
    """Clock position, station counts by state, volume received."""
    return q.status(_con)


@app.get("/api/stations")
def stations():
    """Every station with its current verdict and the reason behind it."""
    return q.stations(_con)


@app.get("/api/episodes")
def episodes(limit: int = 60):
    """Fault episodes, worst first."""
    return q.episodes(_con, limit)


@app.get("/api/station/{station_id}")
def station(station_id: str, hours: int = 336):
    """Recent readings for one station, with the verdict on each."""
    data = q.series(_con, station_id, hours)
    if data["station"] is None:
        raise HTTPException(404, f"no such station: {station_id}")
    return data


@app.get("/api/neighbours/{station_id}")
def neighbours(station_id: str, param: str = "temp_c", hours: int = 336):
    """One station against its five nearest, on the axis the buddy check uses."""
    return q.neighbours(_con, station_id, param, hours)


@app.get("/api/feed")
def feed(station: str = None, hours: int = 336):
    """The quality-controlled stream: bad readings withheld or reconstructed."""
    return q.feed(_con, station, hours)


@app.get("/api/maintenance")
def maintenance():
    """Sensors predicted to need attention, soonest first."""
    return q.maintenance(_con)


@app.get("/api/causes")
def causes():
    """Root-cause classification across all current flags."""
    return q.causes(_con)


@app.get("/api/missed")
def missed():
    """Injected faults inside the screened window that were never flagged."""
    return q.missed(_con)


@app.get("/api/curve")
def curve():
    """Precision and recall as a function of the model threshold."""
    return q.curve(_con)


@app.get("/api/readiness")
def readiness():
    """Per station: how deep its record is, and which checks that unlocks.

    A station without enough history is reported as `provisional` with the
    withheld tests named -- so "no faults" is never read as "healthy" when the
    honest statement is "not enough history to say".
    """
    return q.readiness(_con)


@app.get("/api/metrics")
def metrics():
    """Detection accuracy, measured on stations held out of training."""
    return q.metrics()
