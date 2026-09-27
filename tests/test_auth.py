import pytest
import os
from auth import check, status, enabled

def test_no_keys_allows_all(monkeypatch):
    monkeypatch.delenv("SENTINEL_API_KEYS", raising=False)
    assert check("anything") == True
    assert check(None) == True

def test_valid_key_passes(monkeypatch):
    monkeypatch.setenv("SENTINEL_API_KEYS", "secret-key")
    assert check("secret-key") == True

def test_invalid_key_fails(monkeypatch):
    monkeypatch.setenv("SENTINEL_API_KEYS", "secret-key")
    assert check("wrong-key") == False

def test_status_reports_correctly(monkeypatch):
    monkeypatch.setenv("SENTINEL_API_KEYS", "secret-key")
    st = status()
    assert st["auth"] == "enabled"
    assert st["n_keys"] == 1
    
    monkeypatch.delenv("SENTINEL_API_KEYS", raising=False)
    st = status()
    assert st["auth"] == "open"
