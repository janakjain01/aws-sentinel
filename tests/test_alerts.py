import pytest
import json
import os
from alerts import Router, severity

def test_file_sink_creates_file(tmp_path, db_connection):
    log_file = tmp_path / "alerts.jsonl"
    router = Router(db_connection, log_path=str(log_file), webhook=None, use_email=False, use_sms=False)
    episode = {"station_id": "S1", "root_cause": "DEAD", "hours": 2}
    router.send(episode)
    assert log_file.exists()
    content = log_file.read_text()
    assert "DEAD" in content

def test_severity_mapping():
    assert severity("DEAD", 2) == "critical"
    assert severity("DRIFT", 2) == "warning"
    assert severity("STATISTICAL", 2) == "info"

def test_cooldown_suppression(db_connection, tmp_path):
    log_file = tmp_path / "alerts.jsonl"
    router = Router(db_connection, log_path=str(log_file), webhook=None, use_email=False, use_sms=False)
    episode = {"station_id": "S1", "root_cause": "DEAD"}
    res1 = router.send(episode)
    assert res1["sent"] == True
    res2 = router.send(episode)
    assert res2["sent"] == False

def test_escalation_bypasses_cooldown(db_connection, tmp_path):
    log_file = tmp_path / "alerts.jsonl"
    router = Router(db_connection, log_path=str(log_file), webhook=None, use_email=False, use_sms=False)
    router.send({"station_id": "S1", "root_cause": "STATISTICAL"})
    res2 = router.send({"station_id": "S1", "root_cause": "DEAD"})
    assert res2["sent"] == True

def test_clearing_resets_cooldown(db_connection, tmp_path):
    log_file = tmp_path / "alerts.jsonl"
    router = Router(db_connection, log_path=str(log_file), webhook=None, use_email=False, use_sms=False)
    episode = {"station_id": "S1", "root_cause": "DEAD"}
    router.send(episode)
    router.clear("S1", "DEAD")
    res2 = router.send(episode)
    assert res2["sent"] == True

def test_dispatch_batch(db_connection, tmp_path):
    log_file = tmp_path / "alerts.jsonl"
    router = Router(db_connection, log_path=str(log_file), webhook=None, use_email=False, use_sms=False)
    episodes = [{"station_id": "S1", "root_cause": "DEAD"}, {"station_id": "S2", "root_cause": "STUCK"}]
    res = router.dispatch(episodes)
    assert res["considered"] == 2
    assert res["delivered"] == 2
