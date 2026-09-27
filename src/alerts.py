"""Alert delivery. A dashboard nobody has open is not a monitoring system.

Three sinks, all standard library, no account and no third-party service:

  file      append one JSON line per alert. The default, and the only one that
            is on unless someone configures otherwise -- so a demo never
            pretends to have sent anything.
  webhook   HTTP POST of the alert JSON. This is what an IMD control room's
            existing incident system would consume.
  email     SMTP. Configured entirely from environment variables; with none set
            it reports itself as unconfigured rather than failing at 3 a.m.

The part that matters more than the transport
---------------------------------------------
Alert fatigue is the real failure mode. A station with a stuck sensor produces
a flag every hour; delivering 24 alerts a day for one fault is how an operator
learns to ignore the channel. So delivery is episode-based and rate-limited:

  * one alert per (station, root cause) per COOLDOWN_HOURS
  * an escalation only if the severity class rises
  * a clearing notice when the condition stops, so the queue drains itself

State lives in a table, not in memory, so a restart does not re-send yesterday.
"""
import json
import os
import smtplib
import time
import urllib.error
import urllib.request
from email.message import EmailMessage

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    station_id TEXT NOT NULL,
    root_cause TEXT,
    severity   TEXT,
    reason     TEXT,
    action     TEXT,
    first_ts   TEXT,
    last_ts    TEXT,
    sent_at    TEXT,
    channel    TEXT,
    status     TEXT           -- 'open' | 'cleared'
);
CREATE INDEX IF NOT EXISTS idx_alert_station ON alerts(station_id, root_cause);
"""

COOLDOWN_HOURS = 6
SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}

# A fault that destroys data outright outranks one that biases it.
SEVERITY_BY_CAUSE = {
    "DEAD": "critical",
    "STUCK": "critical",
    "OUT_OF_RANGE": "critical",
    "INCONSISTENT": "warning",
    "SPIKE": "warning",
    "NOISE": "warning",
    "DRIFT": "warning",
    "STATISTICAL": "info",
}


def init(con):
    con.executescript(SCHEMA)
    con.commit()


def severity(root_cause, hours):
    """Class of an episode. Duration escalates: a drift that has run for a week
    is no longer a warning."""
    s = SEVERITY_BY_CAUSE.get(str(root_cause).upper(), "info")
    if hours >= 168 and s == "warning":
        s = "critical"
    return s


# ------------------------------------------------------------------ sinks
def _sink_file(alert, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(alert, default=str) + "\n")
    return True, f"file:{os.path.basename(path)}"


def _sink_webhook(alert, url, timeout=6):
    body = json.dumps(alert, default=str).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300, f"webhook:{r.status}"
    except (urllib.error.URLError, OSError) as e:
        return False, f"webhook:failed:{e.__class__.__name__}"


def _sink_email(alert, cfg):
    m = EmailMessage()
    m["Subject"] = (f"[AWS Sentinel] {alert['severity'].upper()} "
                    f"{alert['station_id']} - {alert['root_cause']}")
    m["From"] = cfg["from"]
    m["To"] = cfg["to"]
    m.set_content(
        f"Station : {alert['station_id']} ({alert.get('name','')})\n"
        f"Cause   : {alert['root_cause']}  [{alert['severity']}]\n"
        f"Detected: {alert['first_ts']}  ->  {alert['last_ts']}"
        f"  ({alert.get('hours','?')} h)\n"
        f"Reason  : {alert['reason']}\n"
        f"Action  : {alert['action']}\n")
    try:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=10) as s:
            if cfg.get("starttls"):
                s.starttls()
            if cfg.get("user"):
                s.login(cfg["user"], cfg["password"])
            s.send_message(m)
        return True, "email:sent"
    except Exception as e:
        return False, f"email:failed:{e.__class__.__name__}"


def _sink_sms(alert, cfg):
    try:
        # Format a concise SMS < 160 chars
        # "[SkyGuard] {severity} {station_id}: {root_cause} - {reason_truncated}"
        sev = alert["severity"].upper()
        sid = alert["station_id"]
        cause = alert["root_cause"]
        reason = alert.get("reason", "")
        # "[SkyGuard] CRITICAL AWS01: DEAD - no readings"
        prefix = f"[SkyGuard] {sev} {sid}: {cause} - "
        rem_len = 160 - len(prefix)
        msg_text = prefix + (reason[:rem_len-3] + "..." if len(reason) > rem_len else reason)
        
        url = cfg["url"]
        headers = {}
        if cfg.get("key"):
            headers["Authorization"] = f"Bearer {cfg['key']}"
        headers["Content-Type"] = "application/json"
        body = json.dumps({"to": cfg["to"], "message": msg_text}).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST", headers=headers)
        with urllib.request.urlopen(req, timeout=6) as r:
            return 200 <= r.status < 300, f"sms:{r.status}"
    except Exception as e:
        return False, f"sms:failed:{e.__class__.__name__}"


def email_config():
    """SMTP settings from the environment, or None if it is not configured."""
    host = os.environ.get("SENTINEL_SMTP_HOST")
    to = os.environ.get("SENTINEL_ALERT_TO")
    if not host or not to:
        return None
    return dict(host=host, port=int(os.environ.get("SENTINEL_SMTP_PORT", "587")),
                user=os.environ.get("SENTINEL_SMTP_USER"),
                password=os.environ.get("SENTINEL_SMTP_PASS"),
                starttls=os.environ.get("SENTINEL_SMTP_TLS", "1") == "1",
                to=to, **{"from": os.environ.get("SENTINEL_ALERT_FROM",
                                                 "aws-sentinel@localhost")})


def sms_config():
    """SMS settings from the environment, or None if it is not configured."""
    url = os.environ.get("SENTINEL_SMS_API_URL")
    to = os.environ.get("SENTINEL_SMS_TO")
    if not url or not to:
        return None
    return dict(url=url, key=os.environ.get("SENTINEL_SMS_API_KEY"), to=to)


class Router:
    """Decides what to send, to where, and -- mostly -- what not to send."""

    def __init__(self, con, log_path=None, webhook=None, use_email=None, use_sms=None):
        self.con = con
        init(con)
        self.log_path = log_path or os.path.join(
            os.path.dirname(__file__), "..", "data", "alerts.jsonl")
        self.webhook = webhook or os.environ.get("SENTINEL_WEBHOOK_URL")
        self.email = email_config() if use_email is None else (
            email_config() if use_email else None)
        self.sms = sms_config() if use_sms is None else (
            sms_config() if use_sms else None)

    def channels(self):
        ch = ["file"]
        if self.webhook:
            ch.append("webhook")
        if self.email:
            ch.append("email")
        if self.sms:
            ch.append("sms")
        return ch

    def _last(self, station_id, cause):
        return self.con.execute(
            """SELECT severity, sent_at, status FROM alerts
               WHERE station_id=? AND root_cause=? ORDER BY id DESC LIMIT 1""",
            (station_id, cause)).fetchone()

    def _suppress(self, station_id, cause, sev):
        """True when this would be noise rather than news."""
        last = self._last(station_id, cause)
        if not last:
            return False
        last_sev, sent_at, status = last
        if status == "cleared":
            return False
        if SEVERITY_ORDER.get(sev, 0) > SEVERITY_ORDER.get(last_sev, 0):
            return False                                   # escalation always goes
        try:
            age = time.time() - time.mktime(time.strptime(sent_at, "%Y-%m-%d %H:%M:%S"))
        except (ValueError, TypeError):
            return False
        return age < COOLDOWN_HOURS * 3600

    def send(self, episode):
        """Deliver one episode if it is worth delivering. Returns a result dict.

        The station key is read as `station_id` or `id`: the API serialises
        episodes with `id`, the engine builds them with `station_id`, and this
        has to accept an episode from either without either side changing.
        """
        sid_key = "station_id" if "station_id" in episode else "id"
        episode = dict(episode, station_id=episode[sid_key])
        cause = str(episode.get("root_cause") or "STATISTICAL")
        hours = int(episode.get("hours") or 0)
        sev = severity(cause, hours)
        sid = episode["station_id"]
        if self._suppress(sid, cause, sev):
            return dict(sent=False, why="within cooldown or no escalation",
                        station_id=sid, root_cause=cause, severity=sev)

        alert = dict(station_id=sid, name=episode.get("name", ""),
                     root_cause=cause, severity=sev,
                     reason=episode.get("reason", ""), action=episode.get("action", ""),
                     first_ts=str(episode.get("start", "")),
                     last_ts=str(episode.get("end", "")), hours=hours,
                     score=episode.get("score"))
        results = [_sink_file(alert, self.log_path)]
        if self.webhook:
            results.append(_sink_webhook(alert, self.webhook))
        if self.email:
            results.append(_sink_email(alert, self.email))
        if self.sms:
            results.append(_sink_sms(alert, self.sms))

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self.con.execute(
            """INSERT INTO alerts(station_id, root_cause, severity, reason, action,
                                  first_ts, last_ts, sent_at, channel, status)
               VALUES(?,?,?,?,?,?,?,?,?,'open')""",
            (sid, cause, sev, alert["reason"], alert["action"], alert["first_ts"],
             alert["last_ts"], now, ",".join(w for _, w in results)))
        self.con.commit()
        return dict(sent=any(ok for ok, _ in results), severity=sev,
                    station_id=sid, root_cause=cause,
                    channels=[w for _, w in results])

    def clear(self, station_id, cause):
        """Mark a condition resolved so the next occurrence alerts again."""
        self.con.execute(
            """UPDATE alerts SET status='cleared'
               WHERE station_id=? AND root_cause=? AND status='open'""",
            (station_id, cause))
        self.con.commit()

    def dispatch(self, episodes, limit=200):
        """Run a batch of episodes through the router. Returns a summary."""
        out = [self.send(e) for e in list(episodes)[:limit]]
        return dict(considered=len(out),
                    delivered=sum(1 for r in out if r.get("sent")),
                    suppressed=sum(1 for r in out if not r.get("sent")),
                    channels=self.channels(), results=out)
