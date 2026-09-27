"""HTTP boundary shared by command-line and MCP callers of an existing decision service.
The endpoint owns connection configuration; its context owns the HTTP session. Borrowing
clients only validate envelopes and exchange JSON, without model or framework ownership.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import math
from typing import Any, AsyncIterator, Dict, Optional
from urllib.parse import urlsplit

from .parsing import parse_request


class ServiceError(RuntimeError):
    """Content-free failure suitable for a terminal or tool result."""


class ServiceEndpoint:
    """Validated connection settings; the default repr never exposes credentials."""

    # Reject ambiguous URLs and invalid timeouts before allocating a network resource.
    def __init__(self, *, url: str = "http://127.0.0.1:30000",
                 api_key: Optional[str] = None, timeout: float = 180.0) -> None:
        if not isinstance(url, str):
            raise ValueError("Service URL must be a string")
        try:
            parsed = urlsplit(url)
            valid = (parsed.scheme in ("http", "https") and parsed.hostname
                     and not parsed.username and not parsed.password
                     and not parsed.query and not parsed.fragment)
            parsed.port
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Service URL must be HTTP(S) without credentials, query, or fragment")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be a finite positive number")
        if api_key is not None and (not isinstance(api_key, str) or not api_key
                                    or any(ord(character) < 32 or ord(character) > 126 for character in api_key)):
            raise ValueError("API key must be non-empty printable ASCII")
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    # Scope the session to its caller; context exit closes it on success, failure, or cancellation.
    @asynccontextmanager
    async def connect(self, *, transport: Any = None) -> AsyncIterator[DecisionClient]:
        try:
            import httpx
        except ImportError:
            raise ImportError("HTTP commands require llms2jev[client]") from None
        headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
        async with httpx.AsyncClient(
            base_url=self.url + "/", headers=headers, timeout=self.timeout,
            follow_redirects=False, transport=transport,
        ) as session:
            yield DecisionClient(session)


class DecisionClient:
    """Borrow a session whose enclosing connection context controls its lifetime."""

    # A borrowed client never closes or replaces the session supplied by its owner.
    def __init__(self, session: Any) -> None:
        self._session = session

    # Liveness means only that the remote service process responds, not that a model is ready.
    async def health(self) -> Dict[str, Any]:
        return await self._request("GET", "health")

    # Model discovery reports the service's advertised aliases rather than upstream inventory.
    async def models(self) -> Dict[str, Any]:
        return await self._request("GET", "v1/models")

    # Reuse the wire parser as the sole input-validation owner before sending model work.
    async def evaluate(self, payload: object) -> Dict[str, Any]:
        try:
            request = parse_request(payload)
        except (TypeError, ValueError):
            raise ServiceError("Invalid decision request; check model, state, and questions") from None
        return await self._request("POST", "v1/systemone", payload=request.to_dict())

    # Strip response bodies, URLs, and transport exceptions from outward-facing diagnostics.
    async def _request(self, method: str, path: str, *, payload: object = None) -> Dict[str, Any]:
        import httpx
        try:
            arguments = {"json": payload} if payload is not None else {}
            response = await self._session.request(method, path, **arguments)
        except httpx.TimeoutException:
            raise ServiceError("Decision service request timed out") from None
        except httpx.RequestError:
            raise ServiceError("Decision service is unreachable") from None
        if not 200 <= response.status_code < 300:
            raise ServiceError("Decision service returned HTTP %s" % response.status_code)
        try:
            result = response.json()
        except (ValueError, UnicodeError):
            raise ServiceError("Decision service returned invalid JSON") from None
        if not isinstance(result, dict):
            raise ServiceError("Decision service returned a non-object response")
        return result
