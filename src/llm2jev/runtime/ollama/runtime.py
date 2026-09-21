from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ...contracts import BinaryScores, BinaryLabels, ChatPrompt, ModelIdentity
from ..lifecycle import AsyncRuntimeLifecycle, RuntimeLifecycle
from .configuration import client_options
from .protocol import OllamaScoring


class OllamaRuntime:
    """Binary scoring through Ollama's one-token chat logprobs API.

    Owns an HTTP client, never the Ollama daemon or its model lifetime.
    The request model is a label; the configured model is always used.
    """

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
            raise ImportError("OllamaRuntime requires llm2jev[ollama]") from error
        self._scoring = OllamaScoring(identity=self.identity, labels=self.labels, keep_alive=keep_alive)
        self._client = httpx.Client(**options)  # type: ignore[arg-type]
        self._lifecycle = RuntimeLifecycle()

    def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        with self._lifecycle.operation():
            del model
            scores = []
            for payload in self._scoring.prepare(prompts):
                response = self._client.post("api/chat", json=payload)
                response.raise_for_status()
                scores.append(self._scoring.decode(response.json()))
            return self._scoring.assemble(scores)

    def close(self) -> None:
        self._lifecycle.close(self._client.close)

    def __enter__(self) -> OllamaRuntime:
        with self._lifecycle.operation():
            return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class AsyncOllamaRuntime:
    """Native async Ollama scoring with an owned, drainable HTTP client."""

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
            raise ImportError("AsyncOllamaRuntime requires llm2jev[ollama]") from error
        self._scoring = OllamaScoring(identity=self.identity, labels=self.labels, keep_alive=keep_alive)
        self._client = httpx.AsyncClient(**options)  # type: ignore[arg-type]
        self._lifecycle = AsyncRuntimeLifecycle()

    async def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        async with self._lifecycle.operation():
            del model
            scores = []
            for payload in self._scoring.prepare(prompts):
                response = await self._client.post("api/chat", json=payload)
                response.raise_for_status()
                scores.append(self._scoring.decode(response.json()))
            return self._scoring.assemble(scores)

    async def aclose(self) -> None:
        await self._lifecycle.close(self._client.aclose)

    async def __aenter__(self) -> AsyncOllamaRuntime:
        async with self._lifecycle.operation():
            return self

    async def __aexit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        await self.aclose()
