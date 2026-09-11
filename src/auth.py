"""API authentication.

Deliberately minimal and deliberately explicit. The service reads keys from the
environment:

    SENTINEL_API_KEYS="key-for-imd-ops,key-for-the-ingest-job"

With that set, every /api route requires  X-API-Key: <one of them>.
With it unset the API is open -- and says so, in the /api/health response and in
a line on the server log at startup, because an auth layer that silently does
nothing is worse than none at all.

Keys are compared with hmac.compare_digest, which takes the same time whichever
character differs; a plain == leaks the key one character at a time to anyone
who can measure the response.
"""
import hmac
import os


def keys():
    raw = os.environ.get("SENTINEL_API_KEYS", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def enabled():
    return bool(keys())


def check(presented):
    """True if this key is one of ours. Constant time in the key contents."""
    if not enabled():
        return True
    if not presented:
        return False
    return any(hmac.compare_digest(presented, k) for k in keys())


def status():
    return dict(auth="enabled" if enabled() else "open",
                n_keys=len(keys()),
                header="X-API-Key",
                note=("set SENTINEL_API_KEYS to require a key on every /api route"
                      if not enabled() else "every /api route requires a valid key"))
