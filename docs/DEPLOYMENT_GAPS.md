# Deployment gaps and next validation steps

This document separates features that are implemented from features that require external
infrastructure or hardware before they can honestly be called validated.

| Item | Status | What is needed to close it |
|---|---|---|
| NOAA real-data screening | **Done** | Already executed; see `data/real_metrics.json` |
| Webhook transport | **Implemented + locally integration-tested** | Test against the target control-room endpoint |
| SMTP transport | **Implemented + locally integration-tested** | Test against the target SMTP service |
| Maintenance projection | **Implemented** | Historical maintenance/failure records for validation |
| IMD network validation | **Pending** | Approved IMD feed/archive and access |
| TLS termination | **Deployment configuration pending** | Production certificate/termination point |
| SMS delivery | **Not implemented** | Choose an approved SMS gateway and credentials |
| ESP32 edge deployment | **Design only** | ESP32 + sensors + firmware/hardware measurements |

## TLS

TLS is a deployment concern rather than part of the dependency-free local server. The
recommended production arrangement is a TLS-terminating reverse proxy in front of the
existing HTTP service. A template is provided in `deploy/nginx.aws-sentinel.conf`.

The template is intentionally not presented as production-ready until certificate paths,
server names, network policy and upstream binding are supplied for the deployment.

## SMS

No SMS provider was selected in the original project, so adding a provider without a
requirement would create an arbitrary external dependency. The current system's alert
contract is transport-neutral enough to add one later. Until a provider is selected and
credentials are available, SMS remains explicitly unimplemented.

## ESP32

`docs/EDGE_SPLIT.md` remains the authoritative edge-design document. It identifies the
local checks that could run on an ESP32, but the repository does not claim hardware support
until the code is flashed and measured on real hardware.
