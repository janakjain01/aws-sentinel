"""FastAPI service.

    uvicorn api:app --reload --port 8000        (from src/)
    python -m uvicorn src.api:app --port 8000   (from the project root)
"""
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import queries as q

ROOT = os.path.join(os.path.dirname(__file__), "..")
UI = os.path.join(ROOT, "ui", "live.html")

app = FastAPI(title="AWS Sentinel", version="1.0",
              description="Health monitoring for automatic weather stations")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_con = q.connect()


@app.get("/", include_in_schema=False)
def index():
    if not os.path.exists(UI):
        return JSONResponse({"service": "AWS Sentinel", "docs": "/docs"})
    return FileResponse(UI)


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


@app.get("/api/missed")
def missed():
    """Injected faults inside the screened window that were never flagged."""
    return q.missed(_con)


@app.get("/api/curve")
def curve():
    """Precision and recall as a function of the model threshold."""
    return q.curve(_con)


@app.get("/api/metrics")
def metrics():
    """Detection accuracy, measured on stations held out of training."""
    return q.metrics()
