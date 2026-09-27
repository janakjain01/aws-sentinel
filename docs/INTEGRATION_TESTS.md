# Integration tests

## Alert delivery

Run:

```bash
PYTHONPATH=src python scripts/integration_alert_test.py
```

The test starts local HTTP and SMTP receivers and exercises the same `src/alerts.py`
transport functions used by the application. It verifies webhook POST delivery, SMTP
message delivery, six-hour suppression, and re-alerting after an episode is cleared.

This is stronger than a unit-only mock because the HTTP and SMTP protocols are exercised
end-to-end over local sockets. It still does **not** prove that a particular external
provider account accepts the message.

## External provider validation

When credentials and an approved endpoint are available, configure:

```text
SENTINEL_WEBHOOK_URL
SENTINEL_SMTP_HOST
SENTINEL_SMTP_PORT
SENTINEL_SMTP_USER
SENTINEL_SMTP_PASS
SENTINEL_SMTP_TLS
SENTINEL_ALERT_FROM
SENTINEL_ALERT_TO
```

Then dispatch through the running API:

```bash
curl -X POST "http://127.0.0.1:8000/api/alerts/dispatch"
```

Do not put credentials into source control. External endpoint validation is intentionally
kept separate from the reproducible local integration test.
