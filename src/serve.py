"""Dependency-free server for the same API.

FastAPI is the real service (src/api.py). This exists so the demo can be run on
any machine with nothing installed but Python -- which, five minutes before a
presentation, is worth having.

    python src/serve.py --port 8000
"""
import argparse, json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alerts as al
import auth
import feedback as fbk
import queries as q

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
UI = os.path.join(ROOT, "ui", "live.html")
MAP_UI = os.path.join(ROOT, "ui", "map_dashboard.html")
SIM_UI = os.path.join(ROOT, "ui", "fault_simulator.html")
TREND_UI = os.path.join(ROOT, "ui", "trend_report.html")
CON = q.connect()
fbk.init(CON)
ROUTER = al.Router(CON)


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=str).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        p, qs = u.path.rstrip("/") or "/", parse_qs(u.query)
        try:
            if p == "/":
                if os.path.exists(UI):
                    return self._send(open(UI, "rb").read(), "text/html; charset=utf-8")
                return self._send({"service": "AWS Sentinel"})
            if p == "/map" and os.path.exists(MAP_UI):
                return self._send(open(MAP_UI, "rb").read(), "text/html; charset=utf-8")
            if p == "/simulator" and os.path.exists(SIM_UI):
                return self._send(open(SIM_UI, "rb").read(), "text/html; charset=utf-8")
            if p == "/trends" and os.path.exists(TREND_UI):
                return self._send(open(TREND_UI, "rb").read(), "text/html; charset=utf-8")
            if (p == "/data/trend_report.json" or p == "/api/trends") and os.path.exists(os.path.join(ROOT, "data", "trend_report.json")):
                return self._send(open(os.path.join(ROOT, "data", "trend_report.json"), "rb").read(), "application/json")
            if p == "/api/health":
                import model as _m
                return self._send(dict(status="ok", auth=auth.status(),
                                       alert_channels=ROUTER.channels(),
                                       explanation=_m.explanation_backend()))
            if not auth.check(self.headers.get("X-API-Key")) and p.startswith("/api"):
                return self._send({"error": "missing or invalid X-API-Key"}, code=401)
            if p == "/api/readiness":
                return self._send(q.readiness(CON))
            if p == "/api/feedback":
                return self._send(fbk.summary(CON))
            if p == "/api/alerts":
                rows = CON.execute(
                    """SELECT station_id, root_cause, severity, reason, action, sent_at,
                              channel, status FROM alerts ORDER BY id DESC LIMIT ?""",
                    (int(qs.get("limit", [100])[0]),)).fetchall()
                return self._send([dict(r) for r in rows])
            if p == "/api/status":
                return self._send(q.status(CON))
            if p == "/api/stations":
                return self._send(q.stations(CON))
            if p == "/api/episodes":
                return self._send(q.episodes(CON, int(qs.get("limit", [60])[0])))
            if p == "/api/metrics":
                return self._send(q.metrics())
            if p == "/api/feed":
                return self._send(q.feed(CON, qs.get("station", [None])[0],
                                         int(qs.get("hours", [336])[0])))
            if p == "/api/maintenance":
                return self._send(q.maintenance(CON))
            if p == "/api/causes":
                return self._send(q.causes(CON))
            if p == "/api/missed":
                return self._send(q.missed(CON))
            if p == "/api/curve":
                return self._send(q.curve(CON))
            if p.startswith("/api/neighbours/"):
                return self._send(q.neighbours(CON, p.rsplit("/", 1)[-1],
                                               qs.get("param", ["temp_c"])[0],
                                               int(qs.get("hours", [336])[0])))
            if p.startswith("/api/station/"):
                sid = p.rsplit("/", 1)[-1]
                data = q.series(CON, sid, int(qs.get("hours", [336])[0]))
                if data["station"] is None:
                    return self._send({"error": f"no such station: {sid}"}, code=404)
                return self._send(data)
            self._send({"error": "not found", "path": p}, code=404)
        except Exception as e:                                  # noqa: BLE001
            self._send({"error": type(e).__name__, "detail": str(e)}, code=500)

    def do_POST(self):
        """The two write endpoints: a field report, and an alert dispatch."""
        u = urlparse(self.path)
        p, qs = u.path.rstrip("/") or "/", parse_qs(u.query)
        if not auth.check(self.headers.get("X-API-Key")):
            return self._send({"error": "missing or invalid X-API-Key"}, code=401)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if p == "/api/feedback":
                return self._send(fbk.record(
                    CON, body["station_id"], body["ts"], body["verdict"],
                    root_cause=body.get("root_cause", ""), rules=body.get("rules", ""),
                    actual=body.get("actual", ""), operator=body.get("operator", ""),
                    note=body.get("note", "")))
            if p == "/api/alerts/dispatch":
                lim = int(qs.get("limit", [50])[0])
                return self._send(ROUTER.dispatch(q.episodes(CON, lim), limit=lim))
            self._send({"error": "not found", "path": p}, code=404)
        except KeyError as e:
            self._send({"error": "missing field", "field": e.args[0]}, code=422)
        except Exception as e:                                  # noqa: BLE001
            self._send({"error": type(e).__name__, "detail": str(e)}, code=500)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print(f"AWS Sentinel on http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
