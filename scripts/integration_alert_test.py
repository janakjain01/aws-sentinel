#!/usr/bin/env python3
"""Local integration tests for AWS Sentinel alert delivery.

This test exercises the real HTTP and SMTP protocols locally, without external
accounts or credentials. It verifies:
  * webhook POST delivery and JSON payload;
  * SMTP delivery using a tiny local SMTP receiver;
  * alert routing records the delivery channels;
  * six-hour suppression prevents duplicate delivery;
  * clearing allows the next episode to alert again.

It deliberately does not claim to validate an external provider. Use a real
webhook/SMTP account separately when credentials are available.
"""
from __future__ import annotations

import email
import json
import os
import queue
import socket
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import alerts


class WebhookHandler(BaseHTTPRequestHandler):
    received = []

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        WebhookHandler.received.append(json.loads(body.decode("utf-8")))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *_args):
        pass


class SMTPReceiver(threading.Thread):
    """Minimal SMTP receiver sufficient for smtplib.SMTP without STARTTLS."""

    daemon = True

    def __init__(self):
        super().__init__()
        self.messages = []
        self.ready = threading.Event()
        self.stop_event = threading.Event()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]

    def run(self):
        self.sock.settimeout(0.2)
        self.ready.set()
        while not self.stop_event.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            try:
                self._session(conn)
            finally:
                conn.close()

    @staticmethod
    def _send(conn, text):
        conn.sendall((text + "\r\n").encode())

    def _session(self, conn):
        self._send(conn, "220 localhost AWS-Sentinel-test")
        data_mode = False
        data = []
        while True:
            line = conn.recv(4096)
            if not line:
                break
            for raw in line.splitlines():
                text = raw.decode("utf-8", "replace")
                if data_mode:
                    if text == ".":
                        msg = "\n".join(data)
                        self.messages.append(email.message_from_string(msg))
                        data = []
                        data_mode = False
                        self._send(conn, "250 2.0.0 OK")
                    else:
                        data.append(text[1:] if text.startswith("..") else text)
                    continue
                cmd = text.upper()
                if cmd.startswith("EHLO") or cmd.startswith("HELO"):
                    self._send(conn, "250-localhost")
                    self._send(conn, "250 OK")
                elif cmd.startswith("MAIL FROM"):
                    self._send(conn, "250 OK")
                elif cmd.startswith("RCPT TO"):
                    self._send(conn, "250 OK")
                elif cmd == "DATA":
                    data_mode = True
                    self._send(conn, "354 End data with <CR><LF>.<CR><LF>")
                elif cmd == "QUIT":
                    self._send(conn, "221 Bye")
                    return
                else:
                    self._send(conn, "250 OK")

    def close(self):
        self.stop_event.set()
        self.sock.close()


def episode():
    return {
        "station_id": "TEST-001",
        "name": "Integration Test Station",
        "root_cause": "STUCK",
        "reason": "temperature frozen",
        "action": "Inspect sensor",
        "start": "2026-09-22 00:00:00",
        "end": "2026-09-22 01:00:00",
        "hours": 1,
        "score": 0.99,
    }


def main():
    tmp = Path("data") / "alert_integration_test.jsonl"
    if tmp.exists():
        tmp.unlink()

    httpd = HTTPServer(("127.0.0.1", 0), WebhookHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    smtp = SMTPReceiver()
    smtp.start()
    smtp.ready.wait(2)

    con = sqlite3.connect(":memory:")
    cfg = {
        "host": "127.0.0.1",
        "port": smtp.port,
        "to": "operator@example.test",
        "from": "aws-sentinel@example.test",
        "starttls": False,
    }

    # Avoid process-wide environment variables: instantiate the router with a
    # real local webhook and inject the local SMTP config for this test.
    router = alerts.Router(
        con,
        log_path=str(tmp),
        webhook=f"http://127.0.0.1:{httpd.server_port}/alert",
        use_email=False,
    )
    router.email = cfg

    first = router.send(episode())
    assert first["sent"], first
    assert "webhook:204" in first["channels"]
    assert any("file:" in c for c in first["channels"])
    assert len(WebhookHandler.received) == 1

    # Same episode within cooldown must be suppressed.
    second = router.send(episode())
    assert not second["sent"], second
    assert len(WebhookHandler.received) == 1

    # Clear the episode, then the next occurrence is deliverable.
    router.clear("TEST-001", "STUCK")
    third = router.send(episode())
    assert third["sent"], third
    assert len(WebhookHandler.received) == 2

    # Exercise the SMTP sink against the local protocol receiver.
    ok, detail = alerts._sink_email({
        "station_id": "TEST-001", "name": "Integration Test Station",
        "root_cause": "STUCK", "severity": "critical",
        "reason": "temperature frozen", "action": "Inspect sensor",
        "first_ts": "2026-09-22 00:00:00", "last_ts": "2026-09-22 01:00:00",
        "hours": 1,
    }, cfg)
    assert ok, detail
    assert smtp.messages, "SMTP receiver did not receive a message"
    assert smtp.messages[-1]["Subject"].startswith("[AWS Sentinel] CRITICAL")

    httpd.shutdown()
    httpd.server_close()
    smtp.close()
    if tmp.exists():
        tmp.unlink()

    print("PASS: local webhook delivery")
    print("PASS: cooldown suppression")
    print("PASS: clearing/re-alert")
    print("PASS: local SMTP delivery")
    print("External webhook/SMTP provider validation remains environment-specific.")


if __name__ == "__main__":
    main()
