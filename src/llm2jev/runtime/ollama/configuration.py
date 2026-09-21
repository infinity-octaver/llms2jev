from __future__ import annotations

import math
from urllib.parse import urlsplit


def client_options(host: str, timeout: float, keep_alive: str) -> dict[str, object]:
    if not isinstance(host, str):
        raise ValueError("host must be an HTTP or HTTPS URL")
    url = urlsplit(host)
    if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
        raise ValueError("host must be an HTTP or HTTPS URL without query or fragment")
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be a finite positive number")
    if not isinstance(keep_alive, str) or not keep_alive.strip():
        raise ValueError("keep_alive must be a non-empty duration string")
    return {"base_url": host.rstrip("/") + "/", "timeout": timeout}


