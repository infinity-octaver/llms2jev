"""HTTP execution adapters that own their clients and borrow shared Ollama scoring policy.
Candidate order follows sequential requests; no retry or text-answer parsing changes
semantics. Lifecycle coordination prevents client shutdown during a request and allows
asynchronous cancellation to release only its operation lease.
"""
from __future__ import annotations

from typing import Any, Sequence

from ...contracts import BinaryScores, BinaryLabels, ChatPrompt, ModelIdentity
from ..lifecycle import AsyncRuntimeLifecycle, RuntimeLifecycle
from .configuration import client_options
from .protocol import OllamaScoring


class OllamaRuntime:
    """Binary scoring through Ollama's one-token chat logprobs API.

    Owns an HTTP client, never the Ollama daemon or its model lifetime.
    The request model is a label; the configured model is always used.
    """

    # Validate shared wire configuration before creating the synchronous client owned by this
    # adapter.
    def __init__(
        self, model: str, *, host: str = "http://localhost:11434",
        timeout: float = 120.0, yes_label: str = "yes", no_label: str = "no",
        keep_alive: str = "5m",
    ) -> None:
        self.identity = ModelIdentity(name=model)
        self.labels = BinaryLabels(yes=yes_label, no=no_label)
        options = client_options(host, timeout, keep_alive)
        try:
            import httpx
        except ImportError as error:
            raise ImportError("OllamaRuntime requires llms2jev[ollama]") from error
        self._scoring = OllamaScoring(identity=self.identity, labels=self.labels, keep_alive=keep_alive)
        self._client = httpx.Client(**options)  # type: ignore[arg-type]
        self._lifecycle = RuntimeLifecycle()

    # Keep the client alive across ordered requests; propagate HTTP failures without implicit
    # retry or text parsing.
    def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        with self._lifecycle.operation():
            del model
            scores = []
            for payload in self._scoring.prepare(prompts):
                response = self._client.post("api/chat", json=payload)
                response.raise_for_status()
                scores.append(self._scoring.decode(response.json()))
            return self._scoring.assemble(scores)

    # Coordinate idempotent client release with active scoring; the external Ollama daemon remains
    # independently owned.
    def close(self) -> None:
        self._lifecycle.close(self._client.close)

    # Check resource readiness before entering a borrowed Python context.
    def __enter__(self) -> OllamaRuntime:
        with self._lifecycle.operation():
            return self

    # Route context exit through the same coordinated release used by explicit shutdown.
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class AsyncOllamaRuntime:
    """Native async Ollama scoring with an owned, drainable HTTP client."""

    # Create an owned async client while leaving loop binding to the first actual operation.
    def __init__(
        self, model: str, *, host: str = "http://localhost:11434",
        timeout: float = 120.0, yes_label: str = "yes", no_label: str = "no",
        keep_alive: str = "5m",
    ) -> None:
        self.identity = ModelIdentity(name=model)
        self.labels = BinaryLabels(yes=yes_label, no=no_label)
        options = client_options(host, timeout, keep_alive)
        try:
            import httpx
        except ImportError as error:
            raise ImportError("AsyncOllamaRuntime requires llms2jev[ollama]") from error
        self._scoring = OllamaScoring(identity=self.identity, labels=self.labels, keep_alive=keep_alive)
        self._client = httpx.AsyncClient(**options)  # type: ignore[arg-type]
        self._lifecycle = AsyncRuntimeLifecycle()

    # Await ordered HTTP evidence under one resource lease; cancellation releases the lease
    # without closing the client.
    async def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        async with self._lifecycle.operation():
            del model
            scores = []
            for payload in self._scoring.prepare(prompts):
                response = await self._client.post("api/chat", json=payload)
                response.raise_for_status()
                scores.append(self._scoring.decode(response.json()))
            return self._scoring.assemble(scores)

    # Await client shutdown through the retryable lifecycle transition rather than closing during
    # active inference.
    async def aclose(self) -> None:
        await self._lifecycle.close(self._client.aclose)

    # Validate readiness on the owning event loop before exposing the runtime to the context body.
    async def __aenter__(self) -> AsyncOllamaRuntime:
        async with self._lifecycle.operation():
            return self

    # Await coordinated shutdown on both normal and exceptional context exit.
    async def __aexit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        await self.aclose()
